

import os
from pathlib import Path
import onnx
import optimum.exporters.onnx
from transformers import WhisperForConditionalGeneration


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

# quantization (da fare)


if __name__ == '__main__':
   #convert_whisper_cache_optimum()
   create_whisper_cache_initializer()