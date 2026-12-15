

import copy
import os
from pathlib import Path
import datasets
import numpy
from numpy.typing import NDArray
import onnx
import onnxruntime
from onnxruntime_extensions import get_library_path
import optimum.exporters.onnx
from transformers import WhisperForConditionalGeneration, WhisperTokenizer
from onnxruntime.quantization import (
    QuantType,
    matmul_nbits_quantizer,
    quant_utils,
    quantize,
    quantize_dynamic
)
import onnx_execution_speech

from os import PathLike


def convert_whisper_cache_optimum():
    # Method to export Whisper to Onnx format with optimum and kv cache
    model_name = "openai/whisper-small"
    save_directory = "onnx/Whisper/Optimum"

    os.makedirs(save_directory, exist_ok=True)

    if((not Path(save_directory + "/encoder_model.onnx").is_file()) or (not Path(save_directory + "/decoder_with_past_model.onnx").is_file())):
      model = WhisperForConditionalGeneration.from_pretrained(model_name, use_cache=True, attn_implementation="eager")
      model.eval()
      optimum.exporters.onnx.onnx_export_from_model(model, Path(save_directory), opset=18, optimize="O1", no_post_process=True)


# this method will be used to create Whisper_cache_initializer.onnx and Whisper_cache_initializer_batch.onnx
def create_whisper_cache_initializer(decoder_path="onnx/Whisper/Optimum/decoder_model.onnx",
                                      model_path_out="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx", 
                                      batch_size=1):
    directory = os.path.dirname(model_path_out)
    os.makedirs(directory, exist_ok=True)

    if(not Path(model_path_out).is_file()):
        # Extract the decoder with `kv_cache` (without `past`) in order to obtain the components to be included in the initializer.
        model = onnx.load_model(decoder_path)

        graph = model.graph
        initializers = graph.initializer
        nodes = graph.node


        # Create a dictionary that maps the name of each initializer in the graph to its associated information.
        initializers_dict = {}
        for initializer in initializers:
            initializers_dict[initializer.name] = initializer

        # We create a list containing the matrix (initializer) for each MatMul that we will use in the kv generator,
        # as well as a list containing all the MatMuls that we will use in the kv generator.
        inputs_list = []
        nodes_list = []
        for node in nodes:
            if((("encoder_attn/k_proj/MatMul" in node.name) or ("encoder_attn/v_proj/MatMul" in node.name) or ("encoder_attn/v_proj/Add" in node.name)) and (node.op_type == "MatMul" or node.op_type == "Add")):
                nodes_list.append(node)
                for input in node.input:
                    if(input in initializers_dict):
                        inputs_list.append(initializers_dict[input])

        del model
        del graph
        del initializers


        count_output_shape = 0
        node_index = 0
        while(node_index < len(nodes_list)):   #for node in nodes
            node = nodes_list[node_index]

            if(("encoder_attn/k_proj/MatMul" in node.name) or ("encoder_attn/v_proj/Add" in node.name)):
                # `for` cycle to find the block number for this node (needed for specifying the name of the transpose output)
                index = 0
                for i in range(32):
                    if("layers."+str(i) in node.name):
                        index = i
                #capiamo se il nodo corrente `e un key o value
                if("/k_proj/" in node.name):
                    isKey = True
                else:
                    isKey = False

                # we create the reshape and add it to node_list
                shape_initializer = onnx.helper.make_tensor(   # A tensor is created that represents the shape of the reshape.
                                        name="shape_"+str(count_output_shape),
                                        data_type=onnx.TensorProto.INT64,
                                        dims=[4],
                                        vals=[batch_size, -1, 12, 64]   # A fixed batch size of 1 is used, allowing -1 to be used in place of a dynamic dimension (since a dynamic dimension cannot be specified within a reshape operation).
                )
                inputs_list.extend([shape_initializer])  # it is added to the graph's initializers
                reshape = onnx.helper.make_node(   # the reshape is created
                                        name="Reshape_custom_"+str(count_output_shape),
                                        op_type="Reshape",
                                        inputs=[node.output[0], "shape_"+str(count_output_shape)],
                                        outputs=["Reshape_custom_output_"+str(count_output_shape)],
                                    )
                nodes_list.insert(node_index+1, reshape)   # it is added to the nodes of the graph
                node_index = node_index+1

                # we create and insert the transpose into node_list
                perm = {"perm": [0, 2, 1, 3]}
                if(isKey):
                    output_name = "present."+str(index)+".encoder.key"
                else:
                    output_name = "present."+str(index)+".encoder.value"
                transpose = onnx.helper.make_node(   # the transpose is created
                                        name="Transpose_custom_"+str(count_output_shape),
                                        op_type="Transpose",
                                        inputs=["Reshape_custom_output_"+str(count_output_shape)],
                                        outputs=[output_name],
                                        **perm
                                    )
                nodes_list.insert(node_index+1, transpose)   # it is added to the nodes of the graph
                node_index = node_index+1


                count_output_shape = count_output_shape+1
            node_index = node_index+1


        # Create inputs
        encoder_hidden_states = onnx.helper.make_tensor_value_info("encoder_hidden_states",
                                                            onnx.TensorProto.FLOAT,
                                                            [batch_size, "encoder_sequence_length", 768])
        # Create outputs
        outputs = []
        for i in range(12):
            outputs.append(onnx.helper.make_tensor_value_info("present."+str(i)+".encoder.key",
                                                            onnx.TensorProto.FLOAT,
                                                            [batch_size, 12, "encoder_sequence_length_out", 64]))

            outputs.append(onnx.helper.make_tensor_value_info("present."+str(i)+".encoder.value",
                                                            onnx.TensorProto.FLOAT,
                                                            [batch_size, 12, "encoder_sequence_length_out", 64]))

        # Create the graph (GraphProto)
        graph_def = onnx.helper.make_graph(
            nodes=nodes_list,
            name="CacheInitializer",
            inputs=[encoder_hidden_states],  # Graph input
            outputs=outputs,  # Graph output
            initializer=inputs_list,
        )

        # Create the model (ModelProto)
        model_def = onnx.helper.make_model(graph_def, producer_name="nie")
        model_def.opset_import[0].version = 23

        onnx.checker.check_model(model_def)
        onnx.save_model(model_def, model_path_out, save_as_external_data=False)
        onnx.shape_inference.infer_shapes_path(model_path_out, model_path_out)
        onnx.checker.check_model(model_path_out)



# here should be inserted the method `adapt_whisper_to_walkie_talkie_mode`, this is the method that will generate the `Whisper_initializer.onnx`
# and `Whisper_detokenizer.onnx` models (neither of which can be quantized).
# These components will be extracted from a specific model called `whisper_cpu_int8_quality_fast.onnx`—likely the whisper model created using Microsoft Olive.
# We need to decide whether to include these models directly in the repository for now (bypassing the generation script)
# or to generate them here and importing or generating the Olive-based model as an input.



def quantize_whisper_4bit(qdq = False, quality=False, outputFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/"):
    accuracy_level = 4
    quant_config = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
        block_size=128, # 2's exponential and >= 16 (128)
        is_symmetric=False, # if true, quantize to Int4. otherwise, quantize to uint4.
        accuracy_level=4, # used by MatMulNbits, see https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#attributes-35,
        quant_format = quant_utils.QuantFormat.QDQ if qdq else quant_utils.QuantFormat.QOperator,
        op_types_to_quantize={"MatMul", "Gather"})
    
    quant_config_int8 = copy.deepcopy(quant_config)
    quant_config_int8.bits = 8

    quant_config_hqq = matmul_nbits_quantizer.HQQWeightOnlyQuantConfig()  #op_types_to_quantize={"MatMul", "Gather"} (Gather non è supportato con HQQ)

    os.makedirs(outputFolder, exist_ok=True)

    #quantization of encoder
    model_fp32_path="onnx/Whisper/Optimum/encoder_model.onnx"
    model_int4_path=outputFolder + "whisper_encoder_4bit.onnx"
    if(not Path(model_int4_path).is_file()):
        _quantize_weight_only(model_fp32_path, model_int4_path, quant_config, get_DenseReluDense_nodes(model_fp32_path) if quality else None, accuracy_level, False)
        if(quality):
            _quantize_weight_only(model_int4_path, model_int4_path, quant_config_int8)
        #set_model_matmul_accuracy_level(model_int4_path, model_int4_path, accuracy_level)


    #quantization of decoder
    model_fp32_path="onnx/Whisper/Optimum/decoder_with_past_model.onnx"
    model_int4_path=outputFolder + "whisper_decoder_4bit.onnx"

    if(not Path(model_int4_path).is_file()):
        _quantize_weight_only(model_fp32_path, model_int4_path, quant_config, get_DenseReluDense_nodes(model_fp32_path) if quality else None, accuracy_level, False)
        if(quality):
            _quantize_weight_only(model_int4_path, model_int4_path, quant_config_int8)
        #set_model_matmul_accuracy_level(model_int4_path, model_int4_path, accuracy_level)


    #quantization of cache init
    model_fp32_path="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx"
    model_int4_path=outputFolder + "whisper_cache_initializer_4bit.onnx"

    if(not Path(model_int4_path).is_file()):
        _quantize_weight_only(model_fp32_path, model_int4_path, quant_config, None, accuracy_level)
        #set_model_matmul_accuracy_level(model_int4_path, model_int4_path, accuracy_level)
    
    print("\n\nFinal models saved in "+outputFolder)





def quantize_whisper_8bit(quality = False, weightOnly = False, qdq = False, outputFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/Int8/"):
    accuracy_level = 4

    quant_config = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
        block_size=128, # 2's exponential and >= 16 (128)
        is_symmetric=False, # if true, quantize to Int4. otherwise, quantize to uint4.
        accuracy_level=accuracy_level, # used by MatMulNbits, see https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#attributes-35,
        quant_format = quant_utils.QuantFormat.QDQ if qdq else quant_utils.QuantFormat.QOperator,
        op_types_to_quantize={"MatMul", "Gather"},
        bits=8)

    quant_config_hqq = matmul_nbits_quantizer.HQQWeightOnlyQuantConfig()  #op_types_to_quantize={"MatMul", "Gather"} (Gather non è supportato con HQQ)

    os.makedirs(outputFolder, exist_ok=True)

    #quantization of encoder
    model_fp32_path="onnx/Whisper/Optimum/encoder_model.onnx"
    model_int8_path= outputFolder + "whisper_encoder_8bit.onnx"
    if(not Path(model_int8_path).is_file()):
        nodes_to_exclude = []
        if(quality):
            nodes_to_exclude = get_DenseReluDense_nodes("onnx/whisper/Optimum_Cache_Optimized/ReducedRam/encoder_model.onnx")
        if(not weightOnly):
            _quantize_dynamic_int8(model_fp32_path, model_int8_path, nodes_to_exclude)
        else:
            _quantize_weight_only(model_fp32_path, model_int8_path, quant_config, nodes_to_exclude, accuracy_level)


    #quantization of decoder
    model_fp32_path="onnx/Whisper/Optimum/decoder_with_past_model.onnx"
    model_int8_path= outputFolder + "whisper_decoder_8bit.onnx"

    if(not Path(model_int8_path).is_file()):
        if(not weightOnly):
            _quantize_dynamic_int8(model_fp32_path, model_int8_path)
        else:
            _quantize_weight_only(model_fp32_path, model_int8_path, quant_config, None, accuracy_level)


    #quantization of cache init
    model_fp32_path="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx"
    model_int8_path= outputFolder + "whisper_cache_initializer_8bit.onnx"

    if(not Path(model_int8_path).is_file()):
        if(not weightOnly):
            _quantize_dynamic_int8(model_fp32_path, model_int8_path)
        else:
            _quantize_weight_only(model_fp32_path, model_int8_path, quant_config, None, accuracy_level)

    print("\n\nFinal models saved in "+outputFolder)




def _quantize_dynamic_int8(model_fp32_path: str, model_int8_path: str, nodes_to_exclude=None):
    quantize_dynamic(Path(model_fp32_path), Path(model_int8_path),
                     per_channel=True, reduce_range=True, weight_type=QuantType.QUInt8, op_types_to_quantize=None,
                     use_external_data_format = False, nodes_to_exclude=nodes_to_exclude,
                     extra_options={"EnableSubgraph": False,
                                    "ActivationSymmetric": False,
                                    "WeightSymmetric": False,
                                    "MatMulConstBOnly": True})


def _quantize_weight_only(model_fp32_path: str, model_int_path: str, quant_config, nodes_to_exclude=None, accuracy_level=None, save_external=False):
    model = quant_utils.load_model_with_shape_infer(Path(model_fp32_path))
    quant = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        model,
        accuracy_level=accuracy_level,
        nodes_to_exclude=nodes_to_exclude, # specify a list of nodes to exclude from quantization
        algo_config=quant_config,)
    quant.process()
    quant.model.save_model_to_file(model_int_path, save_external)


def set_whisper_matmul_accuracy_level(folder: PathLike = "onnx/Whisper/Optimum/ReducedRam/Quantized/", accuracy_level = 4):
    set_model_matmul_accuracy_level(
        folder + "whisper_encoder_4bit.onnx",
        folder + "whisper_encoder_4bit.onnx",
        accuracy_level
    )
    set_model_matmul_accuracy_level(
        folder + "whisper_decoder_4bit.onnx",
        folder + "whisper_decoder_4bit.onnx",
        accuracy_level
    )
    set_model_matmul_accuracy_level(
        folder + "whisper_cache_initializer_4bit.onnx",
        folder + "whisper_cache_initializer_4bit.onnx",
        accuracy_level
    )


def set_model_matmul_accuracy_level(input_path: PathLike, output_path: PathLike, accuracy_level: int):
    directory = os.path.dirname(output_path)
    os.makedirs(directory, exist_ok=True)

    if(output_path == input_path or (not Path(output_path).is_file())):
        model = onnx.load(input_path)
        graph = model.graph
        nodes = graph.node

        # We add the accuracy_level attribute to all MatMulNBits nodes in the model
        for node in nodes:
            if(("/MatMul_Q4" in node.name) and node.op_type == "MatMulNBits"):
                index = 0
                while (index < len(node.attribute)):  # for node in nodes
                    attr = node.attribute[index]
                    if(attr.name == "accuracy_level"):
                        node.attribute.remove(attr)
                        index = index -1
                    index = index + 1
                accuracy_level_attribute = onnx.helper.make_attribute("accuracy_level", accuracy_level, None, onnx.AttributeProto.AttributeType.INT)
                node.attribute.append(accuracy_level_attribute)
                print("Added accuracy level to the node: "+node.name)

        onnx.save_model(model, output_path, save_as_external_data=False)
        onnx.shape_inference.infer_shapes_path(output_path, output_path)
        onnx.checker.check_model(output_path)


def get_DenseReluDense_nodes(path):
    model = onnx.load_model(path)

    graph = model.graph
    initializers = graph.initializer
    nodes = graph.node

    list = []
    for node in nodes:
        if(("DenseReluDense/" in node.name) and ("MatMul" in node.name)):   #DenseReluDense/wo
            list.append(node.name)
            print(node.name)
    print("")
    print("")
    return list


def load_pcm(path: str) -> NDArray[numpy.float32]:
    return numpy.fromfile(path, dtype="<f4")



def test_detokenizer_run(text, tokenizer, detokenizer_session):

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    hf_text = tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    onnx_text = detokenizer_session.run(
        ["str"],
        {
            "sequences": numpy.array(
                [[token_ids]],
                dtype=numpy.int32
            )
        }
    )[0][0][0]

    if hf_text != onnx_text:
        print("\nMISMATCH")
        print("Original:", repr(text))
        print("HF:      ", repr(hf_text))
        print("ONNX:    ", repr(onnx_text))
        print("IDs:     ", token_ids)
        return False

    return True


'''def test_detokenizer():
    # Load Hugging Face tokenizer
    tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-small")

    # Load ONNX detokenizer
    sess_options = onnxruntime.SessionOptions()
    sess_options.register_custom_ops_library(get_library_path())

    detokenizer_session = onnxruntime.InferenceSession(
        "onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        sess_options=sess_options,
        providers=["CPUExecutionProvider"]
    )

    sentences = [
        "L'ONU auspica inoltre di giungere alla creazione.",
        "L’ONU auspica inoltre di giungere alla creazione.",
        "A fronteggiarne gli impatti.",
        "L'acqua tracima da una sezione dell'argine.",
        "Perché la città è così bella?",
        "L'économie française est en difficulté.",
        "Don't forget to close the door.",
        "La temperatura è di 25 °C.",
        "科学の主な目的は、科学的方法です。",
        "今天天气很好。"
    ]

    errors = 0
    for sentence in sentences:
        if not test_detokenizer_run(
            sentence,
            tokenizer,
            detokenizer_session
        ):
            errors += 1

    print("Total sentences:", len(sentences))
    print("Detokenizer errors:", errors)


def test_detokenizer_dataset():
    # Load Hugging Face tokenizer
    tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-small")

    # Load ONNX detokenizer
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED    #ORT_DISABLE_ALL
    sess_options.register_custom_ops_library(get_library_path())

    detokenizer_session = onnxruntime.InferenceSession(
        "onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        sess_options=sess_options,
        providers=["CPUExecutionProvider"]
    )

    dataset = datasets.load_dataset(
        "google/fleurs",
        "it_it",
        split="validation"
    )

    errors = 0
    for text in dataset["raw_transcription"]:
        if not test_detokenizer_run(
            text,
            tokenizer,
            detokenizer_session
        ):
            errors += 1

    print("Total sentences:", len(dataset))
    print("Detokenizer errors:", errors)'''


if __name__ == '__main__':
   #convert_whisper_cache_optimum()
   #create_whisper_cache_initializer()
   #quantize_whisper_4bit()
   #quantize_whisper_8bit()
   #onnx_execution.onnx_execution_whisper_cache_reduced_ram(load_pcm('onnx/audio_mono_16khz_f32le.pcm'), 16000, 'en')
    '''onnx_execution_speech.compare_models_quality_multi_language(
        initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/Int8/whisper_encoder_8bit.onnx",
        decoder_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/Int8/whisper_decoder_8bit.onnx",
        cache_initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/Int8/whisper_cache_initializer_8bit.onnx",
        detokenizer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        modelType = onnx_execution_speech.ModelType.WHISPER, logFile = True, logFileFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/Quality/RTN8bit/",
        logFileName = "whisper_int8"
    )'''
    onnx_execution_speech.compare_models_quality_multi_language(
        initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/Int8Original/whisper_encoder_8bit.onnx",
        decoder_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/Int8Original/whisper_decoder_8bit.onnx",
        cache_initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/Int8Original/whisper_cache_initializer_8bit.onnx",
        detokenizer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        modelType = onnx_execution_speech.ModelType.WHISPER, logFile = True, logFileFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/Quality/Original8bit/",
        logFileName = "whisper_int8"
    )