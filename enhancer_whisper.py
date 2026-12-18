

import copy
import os
from pathlib import Path
import datasets
import librosa
import numpy as np
from numpy.typing import NDArray
import onnx
from onnx import TensorProto, numpy_helper
from onnx import helper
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
from onnx_execution_speech import ModelTypeWhisper

from os import PathLike

from webgpu_adapter_whisper import adapt_whisper


def convert_whisper_cache_optimum():
    # Method to export Whisper to Onnx format with optimum and kv cache
    model_name = "openai/whisper-small"
    save_directory = "onnx/Whisper/Optimum"

    os.makedirs(save_directory, exist_ok=True)

    if((not Path(save_directory + "/encoder_model.onnx").is_file()) or (not Path(save_directory + "/decoder_with_past_model.onnx").is_file())):
      model = WhisperForConditionalGeneration.from_pretrained(model_name, use_cache=True, attn_implementation="eager")
      model.eval()
      optimum.exporters.onnx.onnx_export_from_model(model, Path(save_directory), opset=18, optimize="O1", no_post_process=True)


def convert_whisper_turbo_cache_optimum():
    # Method to export Whisper to Onnx format with optimum and kv cache
    model_name = "openai/whisper-large-v3-turbo"
    save_directory = "onnx/WhisperTurbo/Optimum"

    os.makedirs(save_directory, exist_ok=True)

    if((not Path(save_directory + "/encoder_model.onnx").is_file()) or (not Path(save_directory + "/decoder_with_past_model.onnx").is_file())):
      model = WhisperForConditionalGeneration.from_pretrained(model_name, use_cache=True, attn_implementation="eager")
      model.eval()
      optimum.exporters.onnx.onnx_export_from_model(model, Path(save_directory), opset=18, optimize="O1", no_post_process=True)

def convert_whisper_medium_cache_optimum():
    # Method to export Whisper to Onnx format with optimum and kv cache
    model_name = "openai/whisper-medium"
    save_directory = "onnx/WhisperMedium/Optimum"

    os.makedirs(save_directory, exist_ok=True)

    if((not Path(save_directory + "/encoder_model.onnx").is_file()) or (not Path(save_directory + "/decoder_with_past_model.onnx").is_file())):
      model = WhisperForConditionalGeneration.from_pretrained(model_name, use_cache=True, attn_implementation="eager")
      model.eval()
      optimum.exporters.onnx.onnx_export_from_model(model, Path(save_directory), opset=18, optimize="O1", no_post_process=True)

# this method will be used to create Whisper_cache_initializer.onnx and Whisper_cache_initializer_batch.onnx
def create_whisper_cache_initializer(decoder_path="onnx/Whisper/Optimum/decoder_model.onnx",
                                      model_path_out="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx", 
                                      batch_size=1, model=ModelTypeWhisper.WHISPER):
    directory = os.path.dirname(model_path_out)
    os.makedirs(directory, exist_ok=True)

    if(model == ModelTypeWhisper.WHISPER):
        decoder_layers = 12
        hidden_size = 768
        heads = 12
        head_dimension = 64
    elif(model == ModelTypeWhisper.WHISPER_MEDIUM):
        decoder_layers = 24
        hidden_size = 1024
        heads = 16
        head_dimension = 64
    elif(model == ModelTypeWhisper.WHISPER_TURBO):
        decoder_layers = 4
        hidden_size = 1280
        heads = 20
        head_dimension = 64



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
                for i in range(decoder_layers):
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
                                        vals=[batch_size, -1, heads, head_dimension]   # A fixed batch size of 1 is used, allowing -1 to be used in place of a dynamic dimension (since a dynamic dimension cannot be specified within a reshape operation).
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
                                                            [batch_size, "encoder_sequence_length", hidden_size])
        # Create outputs
        outputs = []
        for i in range(decoder_layers):
            outputs.append(onnx.helper.make_tensor_value_info("present."+str(i)+".encoder.key",
                                                            onnx.TensorProto.FLOAT,
                                                            [batch_size, heads, "encoder_sequence_length_out", head_dimension]))

            outputs.append(onnx.helper.make_tensor_value_info("present."+str(i)+".encoder.value",
                                                            onnx.TensorProto.FLOAT,
                                                            [batch_size, heads, "encoder_sequence_length_out", head_dimension]))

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



def quantize_whisper_4bit(qdq = False, quality=False, inputFolder = "onnx/Whisper/Optimum/", outputFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/"):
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
    model_fp32_path=inputFolder + "encoder_model.onnx"
    model_int4_path=outputFolder + "whisper_encoder_4bit.onnx"
    if(not Path(model_int4_path).is_file()):
        _quantize_weight_only(model_fp32_path, model_int4_path, quant_config, get_DenseReluDense_nodes(model_fp32_path) if quality else None, accuracy_level, False)
        if(quality):
            _quantize_weight_only(model_int4_path, model_int4_path, quant_config_int8)
        #set_model_matmul_accuracy_level(model_int4_path, model_int4_path, accuracy_level)


    #quantization of decoder
    model_fp32_path=inputFolder + "decoder_with_past_model.onnx"
    model_int4_path=outputFolder + "whisper_decoder_4bit.onnx"

    if(not Path(model_int4_path).is_file()):
        _quantize_weight_only(model_fp32_path, model_int4_path, quant_config, get_DenseReluDense_nodes(model_fp32_path) if quality else None, accuracy_level, False)
        if(quality):
            _quantize_weight_only(model_int4_path, model_int4_path, quant_config_int8)
        #set_model_matmul_accuracy_level(model_int4_path, model_int4_path, accuracy_level)


    #quantization of cache init
    model_fp32_path=inputFolder + "ReducedRam/Whisper_cache_initializer.onnx"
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


def load_pcm(path: str) -> NDArray[np.float32]:
    return np.fromfile(path, dtype="<f4")



'''def convert_whisper_initializer_for_turbo_model(
    model_path="Whisper_initializer.onnx",
    model_path_out="Whisper_initializer_128.onnx"
):
    model = onnx.load(model_path)
    graph = model.graph

    # Generate the new Mel filter bank
    mel_filters = librosa.filters.mel(
        sr=16000,
        n_fft=400,
        n_mels=128,
        fmin=0.0,
        fmax=8000.0,
        htk=False,
        norm="slaney",
        dtype=np.float32
    )

    # Replace the original Mel filter bank
    for initializer in graph.initializer:
        if initializer.name == "/Constant_8_output_0":

            new_initializer = numpy_helper.from_array(
                mel_filters,
                name=initializer.name
            )

            initializer.CopyFrom(new_initializer)
            break
    else:
        raise ValueError("Mel filter bank not found")

    # Update intermediate shape metadata
    for value_info in graph.value_info:
        if value_info.name == "/Constant_8_output_0":
            value_info.type.tensor_type.shape.dim[0].dim_value = 128

    # Update output shape
    for output in graph.output:
        if output.name == "log_mel":
            output.type.tensor_type.shape.dim[1].dim_value = 128

    # Validate and save
    onnx.checker.check_model(model, full_check=True)
    onnx.save_model(model, model_path_out)

    print("Conversion completed successfully")'''


def create_whisper_initializer(model_path_out=None, *, turbo=False):
    """Write one ONNX file and return its Path. An existing output is replaced.

    Input audio_pcm: float32 [1, samples], mono 16 kHz, 320..480000 samples.
    Output log_mel: float32 [1, (80 or 128), 3000].
    Matches the Olive graph's frame trimming and log-domain padding.
    """
    bands = 128 if turbo else 80
    path = Path(model_path_out or f"Whisper_initializer_{bands}.onnx")

    # Slaney-spaced triangular filters with area normalization.
    step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / step, bands + 2)
    hz = np.where(mel < 15, mel * (200 / 3), 1000 * np.exp(step * (mel - 15)))
    freqs = np.fft.rfftfreq(400, d=1 / 16000)
    left, center, right = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    rising = (freqs - left) / (center - left)
    falling = (right - freqs) / (right - center)
    weights = np.maximum(0, np.minimum(rising, falling)).astype(np.float32)
    weights *= 2 / (right - left)

    # Periodic Hann window, matching the float32 STFT in Olive.
    phase = np.arange(400, dtype=np.float32) * np.float32(2 * np.pi / 400)
    window = 0.5 - 0.5 * np.cos(phase)
    constants = {
        "hann": window, "mel_filters": weights,
        "hop": np.int64(160), "fft": np.int64(400),
        "reflect_pads": [0, 200, 0, 200], "axis2": [2], "axis3": [3],
        "start": [0], "end": [-2], "target": [3000], "zeros": [0] * 5,
        "eps": np.float32(1e-10), "ln10": np.float32(np.log(10)),
        "log_range": np.float32(8), "four": np.float32(4),
    }
    initializers = [
        numpy_helper.from_array(np.asarray(v, dtype=np.int64 if isinstance(v, list) else None), name=k)
        for k, v in constants.items()
    ]

    node = helper.make_node
    nodes = [
        node("Pad", ["audio_pcm", "reflect_pads"], ["padded"], mode="reflect"),
        node("Unsqueeze", ["padded", "axis2"], ["signal"]),
        node("STFT", ["signal", "hop", "hann", "fft"], ["spectrum"], onesided=1),
        node("Transpose", ["spectrum"], ["bins"], perm=[0, 2, 1, 3]),
        # Olive drops one frame twice. Combine both slices into one.
        node("Slice", ["bins", "start", "end", "axis2"], ["trimmed"]),
        node("Mul", ["trimmed", "trimmed"], ["squared"]),
        node("ReduceSum", ["squared", "axis3"], ["power"], keepdims=0),
        node("MatMul", ["mel_filters", "power"], ["mel"]),
        node("Max", ["mel", "eps"], ["positive"]),
        node("Log", ["positive"], ["ln"]),
        node("Div", ["ln", "ln10"], ["log10"]),
        node("ReduceMax", ["log10"], ["peak"], keepdims=0),
        node("Sub", ["peak", "log_range"], ["floor"]),
        node("Max", ["log10", "floor"], ["clipped"]),
        # Pad the time axis to 3000 using the clip's dynamic log floor.
        node("Shape", ["clipped"], ["frames"], start=2, end=3),
        node("Sub", ["target", "frames"], ["remaining"]),
        node("Concat", ["zeros", "remaining"], ["pads"], axis=0),
        node("Pad", ["clipped", "pads", "floor"], ["fixed"], mode="constant"),
        node("Add", ["fixed", "four"], ["shifted"]),
        node("Div", ["shifted", "four"], ["log_mel"]),
    ]
    graph = helper.make_graph(
        nodes, f"WhisperInitializer_{bands}",
        [helper.make_tensor_value_info("audio_pcm", TensorProto.FLOAT, [1, "samples"])],
        [helper.make_tensor_value_info("log_mel", TensorProto.FLOAT, [1, bands, 3000])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model, full_check=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)
    return path

from importlib.metadata import distribution
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def create_whisper_detokenizer(vocab_path=None, *, exact_copy=False) -> onnx.ModelProto:
    """Use a local multilingual.tiktoken file or the one in openai-whisper.

    Use exact_copy=True to omit the custom opset declaration, as in the original Olive export.
    """
    if vocab_path is None:
        vocab_path = distribution("openai-whisper").locate_file(
            "whisper/assets/multilingual.tiktoken"
        )

    # Whisper's BPE alphabet maps printable bytes to themselves and assigns
    # the remaining bytes consecutive Unicode code points starting at 256.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    alphabet = {b: chr(b) for b in printable}
    remaining = sorted(set(range(256)) - alphabet.keys())
    alphabet.update({b: chr(256 + i) for i, b in enumerate(remaining)})
    byte_decoder = "\n".join(f"{ord(c)}\t{b}" for b, c in alphabet.items())

    vocab = []
    with Path(vocab_path).open(encoding="ascii") as source:
        for line in source:
            encoded, rank = line.split()
            if int(rank) != len(vocab):
                raise ValueError("Expected tokens in ascending ID order starting at 0")
            vocab.append("".join(alphabet[b] for b in b64decode(encoded)))
    if len(vocab) != 50257 or vocab[-1] != "":
        raise ValueError("Expected Whisper's multilingual.tiktoken vocabulary")
    vocab.append("<|endoftext|>")

    # The source uses 99 languages. Their order determines the token IDs.
    special = """
        endoftext startoftranscript en zh de es ru ko fr ja pt tr pl ca nl ar
        sv it id hi fi vi he uk el ms cs ro da hu ta no th ur hr bg lt la mi
        ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw
        gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk
        nn mt sa lb my bo tl mg as tt haw ln ha ba jw su translate transcribe
        startoflm startofprev nocaptions notimestamps
    """.split()
    timestamps = [f"{i / 50:.2f}" for i in range(1501)]
    added_tokens = "\n".join(
        f"{i}\t<|{token}|>" for i, token in enumerate(special + timestamps, 50257)
    )
    # Timestamp IDs are added tokens but are not skipped by this decoder.
    special_ids = "\n".join(map(str, range(50257, 50257 + len(special))))

    cast = helper.make_node(
        "Cast", ["sequences"], ["generated_ids"], to=TensorProto.INT64
    )
    decoder = helper.make_node(
        "BpeDecoder", ["generated_ids"], ["str"],
        name="BpeDecoder_1", domain="ai.onnx.contrib",
        added_tokens=added_tokens,
        all_special_ids=special_ids,
        byte_decoder=byte_decoder,
        id_vocab="\n".join(vocab),
        skip_special_tokens=1,
    )
    sequences = helper.make_tensor_value_info(
        "sequences", TensorProto.INT32, [1, 1, "sequence_length"]
    )
    output = helper.make_tensor_value_info("str", TensorProto.STRING, [1, "text"])
    graph = helper.make_graph(
        [cast, decoder], "WhisperDetokenizer", [sequences], [output]
    )
    # The source leaves the default domain field unset in the protobuf.
    opsets = [onnx.OperatorSetIdProto(version=17)]
    if not exact_copy:
        opsets.append(helper.make_opsetid("ai.onnx.contrib", 1))
    model = helper.make_model(
        graph, producer_name="nie", ir_version=9, opset_imports=opsets
    )
    if not exact_copy:
        onnx.checker.check_model(model)
    return model



if __name__ == '__main__':
    convert_whisper_cache_optimum()
    create_whisper_cache_initializer(decoder_path="onnx/WhisperMedium/Optimum/decoder_model.onnx", model_path_out="onnx/WhisperMedium/Optimum/ReducedRam/Whisper_cache_initializer.onnx", model=ModelTypeWhisper.WHISPER_MEDIUM)
    quantize_whisper_4bit(inputFolder = "onnx/WhisperMedium/Optimum/", outputFolder = "onnx/WhisperMedium/Optimum/ReducedRam/Quantized/")
    #create_whisper_detokenizer()
    create_whisper_initializer(model_path_out="onnx/WhisperMedium/Optimum/ReducedRam/Whisper_initializer.onnx", turbo=False)
    onnx_execution_speech.onnx_execution_whisper_cache_reduced_ram(load_pcm('onnx/audio_mono_16khz_f32le.pcm'), 16000, 'en',
        initializer_path="onnx/WhisperMedium/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_path="onnx/WhisperMedium/Optimum/ReducedRam/Quantized/whisper_encoder_4bit.onnx",
        decoder_path="onnx/WhisperMedium/Optimum/ReducedRam/Quantized/whisper_decoder_4bit.onnx",
        cache_initializer_path="onnx/WhisperMedium/Optimum/ReducedRam/Quantized/whisper_cache_initializer_4bit.onnx",
        detokenizer_path="onnx/WhisperMedium/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        modelType=onnx_execution_speech.ModelTypeWhisper.WHISPER_MEDIUM
    )
    '''#set_model_matmul_accuracy_level("onnx/WhisperTurbo/Optimum/ReducedRam/Quantized/whisper_encoder_4bit_b1.onnx", "onnx/WhisperTurbo/Optimum/ReducedRam/Quantized/whisper_encoder_4bit_b1_4.onnx", 4)
    #set_model_matmul_accuracy_level("onnx/WhisperTurbo/Optimum/ReducedRam/Quantized/whisper_encoder_4bit_b1.onnx", "onnx/WhisperTurbo/Optimum/ReducedRam/Quantized/whisper_encoder_4bit_b1_2.onnx", 2)
    output_path = adapt_whisper(
        source="onnx/Whisper/Optimum/ReducedRam/Quantized/whisper_encoder_4bit.onnx",
        destination="onnx/Whisper/Optimum/ReducedRam/Quantized/whisper_encoder_webgpu.onnx",
        chunks=3,
        block32=True
    )'''