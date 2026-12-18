
import enum
import os
from pathlib import Path
import time
from venv import logger

import datasets
from jiwer import cer, wer
from numpy.typing import NDArray
import onnxruntime
import torch
from transformers import GenerationConfig, pipeline
import numpy as np
from onnxruntime_extensions import get_library_path
from strsimpy.normalized_levenshtein import NormalizedLevenshtein

from onnx_execution import ResultCache



class ModelTypeWhisper(enum.Enum):
    WHISPER = 1
    WHISPER_MEDIUM = 5
    WHISPER_TURBO = 4
    WHISPER_HF = 2
    WHISPER_MEDIUM_HF = 6
    WHISPER_TURBO_HF = 3


generation_config = GenerationConfig.from_pretrained(
    "openai/whisper-small"
)

SUPPRESSED_TOKENS = np.asarray(
    generation_config.suppress_tokens,
    dtype=np.intp
)

BEGIN_SUPPRESSED_TOKENS = np.asarray(
    generation_config.begin_suppress_tokens,
    dtype=np.intp
)

WHISPER_LANGUAGES = [
    "en",
    "zh",
    "de",
    "es",
    "ru",
    "ko",
    "fr",
    "ja",
    "pt",
    "tr",
    "pl",
    "ca",
    "nl",
    "ar",
    "sv",
    "it",
    "id",
    "hi",
    "fi",
    "vi",
    "he",
    "uk",
    "el",
    "ms",
    "cs",
    "ro",
    "da",
    "hu",
    "ta",
    "no",
    "th",
    "ur",
    "hr",
    "bg",
    "lt",
    "la",
    "mi",
    "ml",
    "cy",
    "sk",
    "te",
    "fa",
    "lv",
    "bn",
    "sr",
    "az",
    "sl",
    "kn",
    "et",
    "mk",
    "br",
    "eu",
    "is",
    "hy",
    "ne",
    "mn",
    "bs",
    "kk",
    "sq",
    "sw",
    "gl",
    "mr",
    "pa",
    "si",
    "km",
    "sn",
    "yo",
    "so",
    "af",
    "oc",
    "ka",
    "be",
    "tg",
    "sd",
    "gu",
    "am",
    "yi",
    "lo",
    "uz",
    "fo",
    "ht",
    "ps",
    "tk",
    "nn",
    "mt",
    "sa",
    "lb",
    "my",
    "bo",
    "tl",
    "mg",
    "as",
    "tt",
    "haw",
    "ln",
    "ha",
    "ba",
    "jw",
    "su",
    "yue"
]

WHISPER_START_TOKEN_ID = 50258
WHISPER_TRANSCRIBE_TOKEN_ID = 50359
WHISPER_NO_TIMESTAMPS_TOKEN_ID = 50363


transcription_cache = ResultCache(max_items=50000, ttl_s=float('inf'), save_cache_to_file=False)


def onnx_execution_whisper_cache_reduced_ram(audio_data: NDArray[np.float64] | NDArray[np.float32], sample_rate: int, lang: str,
                                     initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
                                     encoder_path="onnx/Whisper/Optimum/encoder_model.onnx",
                                     decoder_path="onnx/Whisper/Optimum/decoder_with_past_model.onnx",
                                     cache_initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx",
                                     detokenizer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
                                     initializer_session:onnxruntime.InferenceSession|None=None,
                                     encoder_session:onnxruntime.InferenceSession|None=None,
                                     decoder_session:onnxruntime.InferenceSession|None=None,
                                     cache_initializer_session:onnxruntime.InferenceSession|None=None,
                                     detokenizer_session:onnxruntime.InferenceSession|None=None,
                                     modelType = ModelTypeWhisper.WHISPER,
                                     log=True, profiling=False, cacheResults=False):
    init_time = time.time()

    initializer_time_count = 0
    encoder_time_count = 0
    decoder_time_count = 0
    cache_initializer_time_count = 0

    model_turbo = modelType == ModelTypeWhisper.WHISPER_TURBO

    if(modelType == ModelTypeWhisper.WHISPER):
        decoder_layers = 12
        hidden_size = 768
        heads = 12
        head_dimension = 64
    elif(modelType == ModelTypeWhisper.WHISPER_MEDIUM):
        decoder_layers = 24
        hidden_size = 1024
        heads = 16
        head_dimension = 64
    elif(modelType == ModelTypeWhisper.WHISPER_TURBO):
        decoder_layers = 4
        hidden_size = 1280
        heads = 20
        head_dimension = 64

    if(initializer_session is not None):
        initializer_path = initializer_session._model_path

    if(encoder_session is not None):
        encoder_path = encoder_session._model_path

    if(decoder_session is not None):
        decoder_path = decoder_session._model_path

    if(cache_initializer_session is not None):
        cache_initializer_path = cache_initializer_session._model_path

    if(detokenizer_session is not None):
        detokenizer_path = detokenizer_session._model_path


    # preparing encoder inputs
    pcm = np.ascontiguousarray(audio_data, dtype=np.float32)
    audio_tensor = pcm.reshape(1, -1)

    # checking results cache
    if(cacheResults):
        key = transcription_cache.make_cache_key_whisper(
            pcm,
            lang,
            sample_rate,
            initializer_path,
            encoder_path,
            decoder_path,
            cache_initializer_path,
            detokenizer_path
        )

        cached = transcription_cache.get(key)
        if cached is not None:
            return cached
    

    # sessions loading
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED    #ORT_DISABLE_ALL
    sess_options.register_custom_ops_library(get_library_path())
    sess_options.enable_profiling = profiling
    
    if(initializer_session is None):
        initializer_session = onnxruntime.InferenceSession(Path(initializer_path), sess_options=sess_options, providers=providers)
    if(encoder_session is None):
        encoder_session = onnxruntime.InferenceSession(Path(encoder_path), sess_options=sess_options, providers=providers)
    if(decoder_session is None):
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), sess_options=sess_options, providers=providers)
    if(cache_initializer_session is None):
        cache_initializer_session = onnxruntime.InferenceSession(Path(cache_initializer_path), sess_options=sess_options, providers=providers)
    if(detokenizer_session is None):
        detokenizer_session = onnxruntime.InferenceSession(Path(detokenizer_path), sess_options=sess_options, providers=providers)
    

    # encoder execution
    embed_time = time.time()
    encoder_input_ids = initializer_session.run(["log_mel"], {"audio_pcm": audio_tensor})[0]
    initializer_time_count = time.time() - embed_time
    encoder_time = time.time()
    encoderOuput = encoder_session.run(["last_hidden_state"], {"input_features": encoder_input_ids})
    encoder_time_count = time.time() - encoder_time

    # preparing decoder inputs
    languageId = getWhisperLanguageId(lang)
    if(languageId == -1): raise Exception("Language unknown")
    transcribe_token = WHISPER_TRANSCRIBE_TOKEN_ID if not model_turbo else WHISPER_TRANSCRIBE_TOKEN_ID+1
    no_timestamp_token = WHISPER_NO_TIMESTAMPS_TOKEN_ID if not model_turbo else WHISPER_NO_TIMESTAMPS_TOKEN_ID+1
    special_tokens = [WHISPER_START_TOKEN_ID, languageId, transcribe_token, no_timestamp_token]
    decoder_input_ids = torch.tensor([[special_tokens[0]]], dtype=torch.int64).numpy()
    out = -1
    result = []

    output_names = []
    for i in range(decoder_layers):
        output_names.append("present."+str(i)+".encoder.key")
        output_names.append("present."+str(i)+".encoder.value")

    # cache initializer execution
    initializer_time = time.time()
    initialDecoderOutput = cache_initializer_session.run(output_names, {"encoder_hidden_states": encoderOuput[0]})  #
    cache_initializer_time_count = time.time() - initializer_time
    #decoderOutput = initialDecoderOutput

    # first execution using only decoder with past
    output_names = ["logits"]
    for i in range(decoder_layers):
        output_names.append("present."+str(i)+".decoder.key")
        output_names.append("present."+str(i)+".decoder.value")

    input_feed = {"input_ids": decoder_input_ids}
    count = 0
    for i in range(decoder_layers):
        input_feed["past_key_values."+str(i)+".decoder.key"] = torch.zeros(1, heads, 0, head_dimension, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".decoder.value"] = torch.zeros(1, heads, 0, head_dimension, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[count]
        count = count+1

    decoder_time = time.time()
    decoderOutput = decoder_session.run(output_names, input_feed)

    for special_token in special_tokens[1:]:
        decoder_input_ids = torch.tensor([[special_token]], dtype=torch.int64).numpy()
        input_feed["input_ids"] = decoder_input_ids
        count = 1
        for i in range(decoder_layers):
            input_feed["past_key_values."+str(i)+".decoder.key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".decoder.value"] = decoderOutput[count]
            count = count+1

        decoderOutput = decoder_session.run(output_names, input_feed)

    decoder_time_count = time.time() - decoder_time

    logits = decoderOutput[0][0][-1]
    suppress_tokens(logits, True)
    out = logits.argmax()
    result.append(out)

    # preparing decoder inputs for the next iteration
    decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  # the result is used as the sole input_id for the next iteration
    if(log):
        detokenizer_result = detokenizer_session.run(["str"], {"sequences": torch.tensor([[result]], dtype=torch.int32).numpy()})
        print(detokenizer_result[0][0][0]+"\n")

    while(out != 50257):
        if(len(result) >= len(encoder_input_ids[0])*30):
            print("Decoder timeout")
            raise Exception("Decoder timeout")
        
        input_feed = {"input_ids": decoder_input_ids}
        count = 1
        initializer_count = 0
        for i in range(decoder_layers):
            input_feed["past_key_values."+str(i)+".decoder.key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".decoder.value"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1
            input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1

        # decoder with cache execution
        decoder_time = time.time()
        decoderOutput = decoder_session.run(output_names, input_feed)
        decoder_time_count = decoder_time_count + (time.time() - decoder_time)

        logits = decoderOutput[0][0][-1]
        suppress_tokens(logits, False)
        out = logits.argmax()
        result.append(out)
        # preparing decoder inputs for the next iteration
        decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  # the result is used as the sole input_id for the next iteration
        if(log):
            detokenizer_result = detokenizer_session.run(["str"], {"sequences": torch.tensor([[result]], dtype=torch.int32).numpy()})
            print(detokenizer_result[0][0][0]+"\n")

    if(log):
        print("Execution done in: " + str(time.time() - init_time) + " s")
        print("Execution embed done in: " + str(initializer_time_count) + " s")
        print("Execution encoder done in: " + str(encoder_time_count) + " s")
        print("Execution decoder done in: " + str(decoder_time_count) + " s")
        print("Execution cache initializer done in: " + str(cache_initializer_time_count) + " s")

    detokenizer_result = detokenizer_session.run(["str"], {"sequences": torch.tensor([[result]], dtype=torch.int32).numpy()})
    out_text = detokenizer_result[0][0][0]

    if(cacheResults):
        transcription_cache.set(key, out_text)

    return out_text



def huggingface_execution_whisper(audio_data: NDArray[np.float64] | NDArray[np.float32], sample_rate: int, lang: str,
                                       asr=None, beam_size = 1, log=True, cacheResults=False, modelType=ModelTypeWhisper.WHISPER_HF):
    init_time = time.time()

    # preparing inputs
    pcm = np.ascontiguousarray(audio_data, dtype=np.float32).reshape(-1)

    # checking results cache
    if(cacheResults):
        key = transcription_cache.make_cache_key_whisper_hf(pcm, lang, sample_rate, beam_size, modelType)

        cached = transcription_cache.get(key)
        if cached is not None:
            return cached

    # model loading
    if(asr is None):
        if(modelType == ModelTypeWhisper.WHISPER_HF):
            asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device="cpu")
        else:
            asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device="cpu")

    # model execution
    result = asr(pcm, generate_kwargs={
        "language": lang,
        "task": "transcribe",
        "num_beams": beam_size,
        "do_sample": False
    })
    out_text = result["text"]

    if(log):
        print(out_text)
        print("Execution done in: " + str(time.time() - init_time) + " s")

    if(cacheResults):
        transcription_cache.set(key, out_text)

    return out_text


def getWhisperLanguageId(lang: str):
    for index, content in enumerate(WHISPER_LANGUAGES):
        if(content == lang):
            return WHISPER_START_TOKEN_ID + index + 1
    return -1

def suppress_tokens(logits: np.ndarray, first_text_token: bool):
    logits[SUPPRESSED_TOKENS] = -np.inf

    if first_text_token:
        logits[BEGIN_SUPPRESSED_TOKENS] = -np.inf



def compare_models_quality(
        initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_path="onnx/Whisper/Optimum/encoder_model.onnx",
        decoder_path="onnx/Whisper/Optimum/decoder_with_past_model.onnx",
        cache_initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx",
        detokenizer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/whisper_encoder_4bit.onnx",
        decoder_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/whisper_decoder_4bit.onnx",
        cache_initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/whisper_cache_initializer_4bit.onnx",
        detokenizer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        data_dir = "en_us", lang="en", modelType = ModelTypeWhisper.WHISPER, quantModelType = ModelTypeWhisper.WHISPER, logFile = False,
        logFileFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/Quality/RTN4bit/", logFileName = "whisper_quality_RTNPerf", asianLang = False, beamSize = 1
    ):

    if(logFile):
            os.makedirs(logFileFolder, exist_ok=True)
    
    dataset = datasets.load_dataset(
        "google/fleurs",
        name=data_dir,
        split="validation[150:250]"
    )

    providers = ['CPUExecutionProvider']
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED    #ORT_DISABLE_ALL
    sess_options.register_custom_ops_library(get_library_path())

    if(modelType == ModelTypeWhisper.WHISPER or modelType == ModelTypeWhisper.WHISPER_MEDIUM or modelType == ModelTypeWhisper.WHISPER_TURBO):
        initializer_session = onnxruntime.InferenceSession(Path(initializer_path), sess_options=sess_options, providers=providers)
        encoder_session = onnxruntime.InferenceSession(Path(encoder_path), sess_options=sess_options, providers=providers)
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), sess_options=sess_options, providers=providers)
        cache_initializer_session = onnxruntime.InferenceSession(Path(cache_initializer_path), sess_options=sess_options, providers=providers)
        detokenizer_session = onnxruntime.InferenceSession(Path(detokenizer_path), sess_options=sess_options, providers=providers)
    elif(modelType == ModelTypeWhisper.WHISPER_HF):
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device="cpu")
    elif(modelType == ModelTypeWhisper.WHISPER_TURBO_HF):
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device="cpu")

    if(quantModelType == ModelTypeWhisper.WHISPER or quantModelType == ModelTypeWhisper.WHISPER_MEDIUM or quantModelType == ModelTypeWhisper.WHISPER_TURBO):
        initializer_session_quantized = onnxruntime.InferenceSession(Path(initializer_quant_path), sess_options=sess_options, providers=providers)
        encoder_session_quantized = onnxruntime.InferenceSession(Path(encoder_quant_path), sess_options=sess_options, providers=providers)
        decoder_session_quantized = onnxruntime.InferenceSession(Path(decoder_quant_path), sess_options=sess_options, providers=providers)
        cache_initializer_quantized = onnxruntime.InferenceSession(Path(cache_initializer_quant_path), sess_options=sess_options, providers=providers)
        detokenizer_quant_session = onnxruntime.InferenceSession(Path(detokenizer_quant_path), sess_options=sess_options, providers=providers)
    elif(quantModelType == ModelTypeWhisper.WHISPER_HF):
        asr_quant = pipeline("automatic-speech-recognition", model="openai/whisper-small", device="cpu")
    elif(quantModelType == ModelTypeWhisper.WHISPER_TURBO_HF):
        asr_quant = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device="cpu")

    levenshtein = NormalizedLevenshtein()
    sentencesEqual = 0
    sentencesDifferent = 0
    similarity_score_avg = 0
    similarity_score_reference_avg = 0
    similarity_score_reference_no_quant_avg = 0
    wer_score_avg = 0
    wer_score_no_quant_avg = 0
    for dataComplete in dataset:
        audio = dataComplete["audio"]
        audio_array = np.asarray(audio["array"], dtype=np.float32)
        sampling_rate = audio["sampling_rate"]
        transcription = dataComplete["raw_transcription"]
        try:
            # execution with normal encoder and decoder
            if(modelType == ModelTypeWhisper.WHISPER or modelType == ModelTypeWhisper.WHISPER_MEDIUM or modelType == ModelTypeWhisper.WHISPER_TURBO):
                result = onnx_execution_whisper_cache_reduced_ram(audio_array, sampling_rate, lang, initializer_session=initializer_session, encoder_session=encoder_session, decoder_session=decoder_session, cache_initializer_session=cache_initializer_session, detokenizer_session=detokenizer_session, log=False, cacheResults=True, modelType=modelType)
            else:
                result = huggingface_execution_whisper(audio_array, sampling_rate, lang, asr, beam_size=beamSize, log=False, cacheResults=True, modelType=modelType)
            # execution with quantized encoder and decoder
            if(quantModelType == ModelTypeWhisper.WHISPER or quantModelType == ModelTypeWhisper.WHISPER_MEDIUM or quantModelType == ModelTypeWhisper.WHISPER_TURBO):
                result_quantized = onnx_execution_whisper_cache_reduced_ram(audio_array, sampling_rate, lang, initializer_session=initializer_session_quantized, encoder_session=encoder_session_quantized, decoder_session=decoder_session_quantized, cache_initializer_session=cache_initializer_quantized, detokenizer_session=detokenizer_quant_session, log=False, cacheResults=True, modelType=modelType)
            else:
                result_quantized = huggingface_execution_whisper(audio_array, sampling_rate, lang, asr_quant, beam_size=beamSize, log=False, cacheResults=True, modelType=quantModelType)

            similarity_score = 1
            similarity_score_reference = 1
            similarity_score_reference_no_quant = 1
            wer_score = 0
            wer_score_no_quant = 0
            if(result != result_quantized):
                print('')
                print("The sentence |"+transcription+"| is different")
                print("Normal: "+result)
                print("Quantized: "+result_quantized)
                sentencesDifferent = sentencesDifferent+1
                similarity_score = levenshtein.similarity(result, result_quantized)
                similarity_score_reference = levenshtein.similarity(transcription, result_quantized)
                similarity_score_reference_no_quant = levenshtein.similarity(transcription, result)
                wer_score = (wer(transcription, result_quantized) if not asianLang else cer(transcription, result_quantized))*100
                wer_score_no_quant = (wer(transcription, result) if not asianLang else cer(transcription, result))*100
                print("Similarity Score: "+str(similarity_score))
                print("Similarity Score Reference: "+str(similarity_score_reference))
                print("Similarity Score Reference No Quant: "+str(similarity_score_reference_no_quant))
                print("WER Score: "+str(wer_score))
                print("WER Score Non quantized: "+str(wer_score_no_quant))
                if(logFile):
                    with open(logFileFolder + logFileName + "_" + lang + ".txt", 'a+') as f:
                        f.write("\n")
                        f.write("The sentence |"+transcription+"| is different\n")
                        f.write("Normal: "+result+"\n")
                        f.write("Quantized: "+result_quantized+"\n")
                        f.write("Similarity Score: "+str(similarity_score)+"\n")
                        f.write("Similarity Score Reference: "+str(similarity_score_reference)+"\n")
                        f.write("Similarity Score Reference No Quant: "+str(similarity_score_reference_no_quant)+"\n")
                        f.write("WER Score: "+str(wer_score)+"\n")
                        f.write("WER Score Non quantized: "+str(wer_score_no_quant)+"\n")
            else:
                similarity_score_reference = levenshtein.similarity(transcription, result_quantized)
                similarity_score_reference_no_quant = levenshtein.similarity(transcription, result)
                wer_score = (wer(transcription, result_quantized) if not asianLang else cer(transcription, result_quantized))*100
                wer_score_no_quant = (wer(transcription, result) if not asianLang else cer(transcription, result))*100
                sentencesEqual = sentencesEqual+1

            similarity_score_avg = similarity_score_avg + similarity_score
            similarity_score_reference_avg = similarity_score_reference_avg + similarity_score_reference
            similarity_score_reference_no_quant_avg = similarity_score_reference_no_quant_avg + similarity_score_reference_no_quant
            wer_score_avg = wer_score_avg + wer_score
            wer_score_no_quant_avg = wer_score_no_quant_avg + wer_score_no_quant
        except Exception as e:
            logger.error('Failed to upload to ftp: %s', repr(e))
            print("Error transcribing: "+transcription)

    similarity_score_avg = similarity_score_avg/len(dataset)
    similarity_score_reference_avg = similarity_score_reference_avg/len(dataset)
    similarity_score_reference_no_quant_avg = similarity_score_reference_no_quant_avg/len(dataset)
    wer_score_avg = wer_score_avg/len(dataset)
    wer_score_no_quant_avg = wer_score_no_quant_avg/len(dataset)

    print('')
    print('')
    print("Sentences equals: "+str(sentencesEqual))
    print("Sentences different: "+str(sentencesDifferent))
    print("Similarity score avg: "+str(similarity_score_avg))
    print("Similarity score reference avg: "+str(similarity_score_reference_avg))
    print("Similarity score reference no quant avg: "+str(similarity_score_reference_no_quant_avg))
    print("WER score avg: "+str(wer_score_avg))
    print("WER score no quant avg: "+str(wer_score_no_quant_avg))
    
    if(logFile):
        with open(logFileFolder + logFileName + "_" + lang + ".txt", 'a+') as f:
            f.write("\n\n")
            f.write("Sentences equals: "+str(sentencesEqual)+"\n")
            f.write("Sentences different: "+str(sentencesDifferent)+"\n")
            f.write("Similarity score avg: "+str(similarity_score_avg)+"\n")
            f.write("Similarity score reference avg: "+str(similarity_score_reference_avg)+"\n")
            f.write("Similarity score reference no quant avg: "+str(similarity_score_reference_no_quant_avg)+"\n")
            f.write("WER score avg: "+str(wer_score_avg)+"\n")
            f.write("WER score no quant avg: "+str(wer_score_no_quant_avg)+"\n")
    
    return similarity_score_avg, similarity_score_reference_avg, wer_score_avg


def compare_models_quality_multi_language(
        initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_path="onnx/Whisper/Optimum/encoder_model.onnx",
        decoder_path="onnx/Whisper/Optimum/decoder_with_past_model.onnx",
        cache_initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx",
        detokenizer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/whisper_encoder_4bit.onnx",
        decoder_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/whisper_decoder_4bit.onnx",
        cache_initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Quantized/whisper_cache_initializer_4bit.onnx",
        detokenizer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        modelType = ModelTypeWhisper.WHISPER, quantModelType = ModelTypeWhisper.WHISPER, logFile = True,
        logFileFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/Quality/RTN4bit/", logFileName = "whisper_quality_RTN4bit", beamSize = 1
    ):
    
    if(logFile):
        os.makedirs(logFileFolder, exist_ok=True)

    languages = ["it", "zh", "ja", "es", "fr", "en"]

    similarity_score_it, similarity_score_ref_it, wer_score_it = compare_models_quality(initializer_path, encoder_path, decoder_path, cache_initializer_path, detokenizer_path,
                                                    initializer_quant_path, encoder_quant_path, decoder_quant_path, cache_initializer_quant_path, detokenizer_quant_path,
                                                    data_dir="it_it", lang=languages[0], modelType=modelType, quantModelType=quantModelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName, beamSize=beamSize)  #italian
    similarity_score_zh, similarity_score_ref_zh, wer_score_zh = compare_models_quality(initializer_path, encoder_path, decoder_path, cache_initializer_path, detokenizer_path,
                                                    initializer_quant_path, encoder_quant_path, decoder_quant_path, cache_initializer_quant_path, detokenizer_quant_path,
                                                    data_dir="cmn_hans_cn", lang=languages[1], modelType=modelType, quantModelType=quantModelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName, asianLang=True, beamSize=beamSize)  #chinese (simplified)
    similarity_score_ja, similarity_score_ref_ja, wer_score_ja = compare_models_quality(initializer_path, encoder_path, decoder_path, cache_initializer_path, detokenizer_path,
                                                    initializer_quant_path, encoder_quant_path, decoder_quant_path, cache_initializer_quant_path, detokenizer_quant_path,
                                                    data_dir="ja_jp", lang=languages[2], modelType=modelType, quantModelType=quantModelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName, asianLang=True, beamSize=beamSize)  #japanese
    similarity_score_es, similarity_score_ref_es, wer_score_es = compare_models_quality(initializer_path, encoder_path, decoder_path, cache_initializer_path, detokenizer_path,
                                                    initializer_quant_path, encoder_quant_path, decoder_quant_path, cache_initializer_quant_path, detokenizer_quant_path,
                                                    data_dir="es_419", lang=languages[3], modelType=modelType, quantModelType=quantModelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName, beamSize=beamSize)  #spanish
    similarity_score_fr, similarity_score_ref_fr, wer_score_fr = compare_models_quality(initializer_path, encoder_path, decoder_path, cache_initializer_path, detokenizer_path,
                                                    initializer_quant_path, encoder_quant_path, decoder_quant_path, cache_initializer_quant_path, detokenizer_quant_path,
                                                    data_dir="fr_fr", lang=languages[4], modelType=modelType, quantModelType=quantModelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName, beamSize=beamSize)  #french
    similarity_score_en, similarity_score_ref_en, wer_score_en = compare_models_quality(initializer_path, encoder_path, decoder_path, cache_initializer_path, detokenizer_path,
                                                    initializer_quant_path, encoder_quant_path, decoder_quant_path, cache_initializer_quant_path, detokenizer_quant_path,
                                                    data_dir="en_us", lang=languages[5], modelType=modelType, quantModelType=quantModelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName, beamSize=beamSize)  #english
        

    similarity_score_avg = (similarity_score_it + similarity_score_zh + similarity_score_ja + similarity_score_es + similarity_score_fr + similarity_score_en)/6
    similarity_score_ref_avg = (similarity_score_ref_it + similarity_score_ref_zh + similarity_score_ref_ja + similarity_score_ref_es + similarity_score_ref_fr + similarity_score_ref_en)/6
    wer_score_avg = (wer_score_it + wer_score_zh + wer_score_ja + wer_score_es + wer_score_fr + wer_score_en)/6

    print("TOTAL Similarity score avg: "+str(similarity_score_avg))
    print("TOTAL Similarity score reference avg: "+str(similarity_score_ref_avg))
    print("TOTAL WER score avg: "+str(wer_score_avg))
    if(logFile):
        with open(logFileFolder + logFileName + ".txt", 'a+') as f:
            f.write("TOTAL Similarity score avg: "+str(similarity_score_avg)+"\n")
            f.write("TOTAL Similarity score reference avg: "+str(similarity_score_ref_avg)+"\n")
            f.write("TOTAL WER score avg: "+str(wer_score_avg)+"\n")


if __name__ == '__main__':
    '''compare_models_quality_multi_language(
        initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_path="onnx/Whisper/Optimum/encoder_model.onnx",
        decoder_path="onnx/Whisper/Optimum/decoder_with_past_model.onnx",
        cache_initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx",
        detokenizer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_quant_path="onnx/Whisper/Optimum/encoder_model.onnx",
        decoder_quant_path="onnx/Whisper/Optimum/decoder_with_past_model.onnx",
        cache_initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx",
        detokenizer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        modelType = ModelTypeWhisper.WHISPER_HF, quantModelType = ModelTypeWhisper.WHISPER, logFile = True, 
        logFileFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/Quality/NonQuantizedAndHF2/", beamSize=1, logFileName = "whisper_hf"
    )
    compare_models_quality_multi_language(
        initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_path="onnx/Whisper/Optimum/encoder_model.onnx",
        decoder_path="onnx/Whisper/Optimum/decoder_with_past_model.onnx",
        cache_initializer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx",
        detokenizer_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_quant_path="onnx/Whisper/Optimum/encoder_model.onnx",
        decoder_quant_path="onnx/Whisper/Optimum/decoder_with_past_model.onnx",
        cache_initializer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_cache_initializer.onnx",
        detokenizer_quant_path="onnx/Whisper/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        modelType = ModelTypeWhisper.WHISPER_HF, quantModelType = ModelTypeWhisper.WHISPER, logFile = True, 
        logFileFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/Quality/NonQuantizedAndHfBeam5/", beamSize=5, logFileName = "whisper_normal"
    )
    compare_models_quality_multi_language(
        initializer_path="onnx/WhisperTurbo/Optimum/ReducedRam/Whisper_initializer_128.onnx",
        encoder_path="onnx/WhisperTurbo/Optimum/encoder_model.onnx",
        decoder_path="onnx/WhisperTurbo/Optimum/decoder_with_past_model.onnx",
        cache_initializer_path="onnx/WhisperTurbo/Optimum/ReducedRam/Whisper_cache_initializer.onnx",
        detokenizer_path="onnx/WhisperTurbo/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        initializer_quant_path="onnx/WhisperTurbo/Optimum/ReducedRam/Whisper_initializer_128.onnx",
        encoder_quant_path="onnx/WhisperTurbo/Optimum/ReducedRam/Quantized/whisper_encoder_4bit.onnx",
        decoder_quant_path="onnx/WhisperTurbo/Optimum/ReducedRam/Quantized/whisper_decoder_4bit.onnx",
        cache_initializer_quant_path="onnx/WhisperTurbo/Optimum/ReducedRam/Quantized/whisper_cache_initializer_4bit.onnx",
        detokenizer_quant_path="onnx/WhisperTurbo/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        modelType = ModelTypeWhisper.WHISPER_TURBO, quantModelType = ModelTypeWhisper.WHISPER_TURBO, logFile = True, 
        logFileFolder = "onnx/Whisper/Optimum/ReducedRam/Quantized/Quality/TurboRTN4bit/", beamSize=1, logFileName = "whisper_turbo"
    )'''
    compare_models_quality_multi_language(
        initializer_path="onnx/WhisperMedium/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_path="onnx/WhisperMedium/Optimum/encoder_model.onnx",
        decoder_path="onnx/WhisperMedium/Optimum/decoder_with_past_model.onnx",
        cache_initializer_path="onnx/WhisperMedium/Optimum/ReducedRam/Whisper_cache_initializer.onnx",
        detokenizer_path="onnx/WhisperMedium/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        initializer_quant_path="onnx/WhisperMedium/Optimum/ReducedRam/Whisper_initializer.onnx",
        encoder_quant_path="onnx/WhisperMedium/Optimum/ReducedRam/Quantized/whisper_encoder_4bit.onnx",
        decoder_quant_path="onnx/WhisperMedium/Optimum/ReducedRam/Quantized/whisper_decoder_4bit.onnx",
        cache_initializer_quant_path="onnx/WhisperMedium/Optimum/ReducedRam/Quantized/whisper_cache_initializer_4bit.onnx",
        detokenizer_quant_path="onnx/WhisperMedium/Optimum/ReducedRam/Whisper_detokenizer.onnx",
        modelType = ModelTypeWhisper.WHISPER_MEDIUM, quantModelType = ModelTypeWhisper.WHISPER_MEDIUM, logFile = True, 
        logFileFolder = "onnx/WhisperMedium/Optimum/ReducedRam/Quantized/Quality/RTN4bit/", beamSize=1, logFileName = "whisper_int4"
    )
    #compare_models_quality_multi_language()

      