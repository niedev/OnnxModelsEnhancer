from collections import OrderedDict
import enum
import hashlib
import os
from pathlib import Path
import pickle
import time

import datasets
from numpy.typing import NDArray
import onnxruntime
import torch
from transformers import AutoModelForCausalLM, GenerationConfig, NllbTokenizer, T5Tokenizer, AutoTokenizer, AutoConfig, PreTrainedTokenizerBase, GemmaTokenizer, HunYuanDenseV1ForCausalLM, HunYuanDenseV1Model
from strsimpy.normalized_levenshtein import NormalizedLevenshtein
import numpy as np
from onnxruntime_extensions import get_library_path

from hy_mt_optimum_exporter import GPTQConfigDict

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



class TranslationCache:
    def __init__(self, max_items=1000, ttl_s=24*3600, cache_file="Cache/translation_cache.pkl", save_cache_to_file=True):
        self.max_items = max_items
        self.ttl_s = ttl_s
        self._data = OrderedDict()  # key -> (timestamp, value)
        self.cache_file = cache_file
        self.save_cache_to_file = save_cache_to_file
        self._load_from_file()

    def get(self, key):
        item = self._data.get(key)
        if not item:
            return None
        ts, val = item
        if time.time() - ts > self.ttl_s:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return val

    def set(self, key, value):
        self._data[key] = (time.time(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)
        if(self.save_cache_to_file): self._save_to_file()

    def make_cache_key(self, text, tgt_lang, encoder_path, decoder_path, initializer_path, embed_path):
        payload = "\n".join([
            "v1",  # bump when you change logic
            tgt_lang,
            encoder_path, decoder_path, initializer_path, embed_path,
            text
        ]).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    
    def make_cache_key_gen(self, text, src_lang, tgt_lang, decoder_path):
        payload = "\n".join([
            "v1",  # bump when you change logic
            src_lang,
            tgt_lang, decoder_path,
            text
        ]).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def make_cache_key_whisper(
        self,
        audio_data: NDArray[np.float32],
        lang,
        sample_rate,
        initializer_path,
        encoder_path,
        decoder_path,
        cache_initializer_path,
        detokenizer_path):

        payload = "\n".join([
            "whisper_v1", 
            lang,
            str(sample_rate),
            str(initializer_path),
            str(encoder_path),
            str(decoder_path),
            str(cache_initializer_path),
            str(detokenizer_path)
        ]).encode("utf-8")

        h = hashlib.sha256()
        h.update(payload)
        h.update(b"\x00")
        h.update(memoryview(audio_data).cast("B"))

        return h.hexdigest()

    # private helpers
    def _load_from_file(self):
        if not os.path.exists(self.cache_file):
            return

        try:
            with open(self.cache_file, "rb") as f:
                data = pickle.load(f)

            # Only accept if it looks valid
            if isinstance(data, OrderedDict):
                self._data = data

            # Clean expired items on load
            now = time.time()
            expired = [k for k, (ts, _) in self._data.items()
                       if now - ts > self.ttl_s]

            for k in expired:
                del self._data[k]

        except Exception:
            # If anything goes wrong (corrupt file, etc.), start fresh
            self._data = OrderedDict()

    def _save_to_file(self):
        try:
            with open(self.cache_file, "wb") as f:
                pickle.dump(self._data, f)
        except Exception as e:
            # You might want logging here in a real app
            print(f"Warning: could not save cache: {e}")



translation_cache = TranslationCache(max_items=50000, ttl_s=float('inf'), save_cache_to_file=False)
transcription_cache = TranslationCache(max_items=50000, ttl_s=float('inf'), save_cache_to_file=False)

def onnx_execution(text, src_lang, tgt_lang):
    # caricamento encoder session
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',
    encoder_session = onnxruntime.InferenceSession('onnx/NLLBScript/600M/quantized/NLLB_encoder_quantized.onnx', providers=providers)
    # caricamento decoder session
    #decoder_session = onnxruntime.InferenceSession('onnx/NLLBScript/600M/quantized/Optimum/Static/NLLB_decoder_quantized2.onnx', providers=providers)
    #decoder_session = onnxruntime.InferenceSession('onnx/NLLBScript/600M/quantized/NLLB_decoder_complete_quantized.onnx', providers=providers)
    decoder_session = onnxruntime.InferenceSession('onnx/NLLBScript/600M/quantized/Optimum/Static/Test/NLLB_decoder_quantized2.onnx', providers=providers)
    #prepariamo gli input dell'encoder
    tokenizer = NllbTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang=src_lang, tgt_lang=tgt_lang)
    inputEncoder = tokenizer(text, max_length=256, padding='max_length', return_tensors='pt')
    encoder_input_ids = inputEncoder.input_ids.numpy()
    encoder_attention_mask = inputEncoder.attention_mask.numpy()
    #esecuzione dell'encoder
    encoderOuput = encoder_session.run(["last_hidden_state"], {"input_ids": encoder_input_ids, "attention_mask": encoder_attention_mask})
    # prepariamo gli input del decoder
    decoder_input_ids_pt = torch.cat([torch.tensor([[2, tokenizer.convert_tokens_to_ids(tgt_lang)]], dtype=torch.int64), torch.ones(1, 256 - 2, dtype=torch.int64)], dim=1)
    decoder_input_ids = decoder_input_ids_pt.numpy()
    decoder_attention_mask = torch.cat([torch.tensor([[1,1]], dtype=torch.int64), torch.zeros(1,256-2, dtype=torch.int64)], dim=1).numpy()
    out = -1
    i = 1
    result = []
    while(out != 2):
        #esecuzione del decoder
        decoderOutput = decoder_session.run(["logits"],
                                           {"input_ids": decoder_input_ids,
                                                    "attention_mask": decoder_attention_mask,
                                                    "encoder_hidden_states": encoderOuput[0],
                                                    "encoder_attention_mask": encoder_attention_mask})
        test = decoderOutput[0][0][i, :]
        out = test.argmax()
        result.append(out)
        #prepariamo gli input del decoder per la prossima iterazione
        decoder_input_ids[0][1+i] = out  #si modifica il primo padding inserendo il nuovo valore
        decoder_attention_mask[0][1 + i] = 1  # si modifica il primo valore 0 inserendo 1 al suo posto (in pratica allunghiamo di 1 i valori a cui dobbiamo stare attenti)
        print(tokenizer.decode(result))  # _convert_id_to_token(out)
        i = i+1


def onnx_execution_madlad(text, tgt_lang, decoder_path = "onnx/Madlad/Optimum/decoder_model.onnx"):
    text = "<2"+tgt_lang+"> "+text
    model_name = 'jbochi/madlad400-3b-mt'
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    # caricamento encoder session
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',
    #encoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Script/DynamicQuantization/Madlad_encoder_quantized.onnx"))
    encoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Optimum/encoder_model.onnx"), providers=providers)
    # caricamento decoder session
    #decoder_session = onnxruntime.InferenceSession('onnx/NLLBScript/600M/quantized/Optimum/Static/NLLB_decoder_quantized2.onnx', providers=providers)
    #decoder_session = onnxruntime.InferenceSession('onnx/NLLBScript/600M/quantized/NLLB_decoder_complete_quantized.onnx', providers=providers)
    #decoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Script/DynamicQuantization/Madlad_decoder_quantized.onnx"))
    #decoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Script/StaticQuantization/Test/Madlad_decoder_quantized_static_test.onnx"), providers=providers)
    #decoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Optimized/2D/Optimized/Madlad_decoder_2D_optimized.onnx"), providers=providers)
    #decoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Optimized/Madlad_decoder_optimized.onnx"), providers=providers)
    decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers)
    #prepariamo gli input dell'encoder
    inputEncoder = tokenizer(text, max_length=128, padding='max_length', return_tensors='pt')
    encoder_input_ids = inputEncoder.input_ids.numpy()
    encoder_attention_mask = inputEncoder.attention_mask.numpy()
    #esecuzione dell'encoder
    encoderOuput = encoder_session.run(["last_hidden_state"], {"input_ids": encoder_input_ids, "attention_mask": encoder_attention_mask})
    # prepariamo gli input del decoder
    decoder_input_ids_pt = torch.cat([torch.tensor([[0]], dtype=torch.int64), torch.ones(1, 128 - 1, dtype=torch.int64)], dim=1)
    decoder_input_ids = decoder_input_ids_pt.numpy()
    decoder_attention_mask = torch.cat([torch.tensor([[1]], dtype=torch.int64), torch.zeros(1,128-1, dtype=torch.int64)], dim=1).numpy()
    out = -1
    i = 1
    result = []
    while(out != 2):
        #esecuzione del decoder
        decoderOutput = decoder_session.run(["logits"],
                                           {"input_ids": decoder_input_ids,
                                                    "encoder_hidden_states": encoderOuput[0],
                                                    "encoder_attention_mask": encoder_attention_mask})
        test = decoderOutput[0][0][i, :]
        out = test.argmax()
        result.append(out)
        #prepariamo gli input del decoder per la prossima iterazione
        decoder_input_ids[0][1+i] = out  #si modifica il primo padding inserendo il nuovo valore
        decoder_attention_mask[0][1 + i] = 1  # si modifica il primo valore 0 inserendo 1 al suo posto (in pratica allunghiamo di 1 i valori a cui dobbiamo stare attenti)
        print(tokenizer.decode(result))  # _convert_id_to_token(out)
        i = i+1

    #per ora testa solo la prima parola (quel che basta per capire se il modello funziona), eventualmente poi se servir`a fargli generare tutto e poi tradurlo in testo col tokenizer



def onnx_execution_madlad_cache(text, tgt_lang, decoder_path):
    text = "<2"+tgt_lang+"> "+text
    model_name = 'jbochi/madlad400-3b-mt'
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    # caricamento encoder session
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',
    #encoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Script/DynamicQuantization/Madlad_encoder_quantized.onnx"))
    #encoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Optimum_Cache/DynamicQuantization/Madlad_encoder_quantized.onnx"), providers=providers)
    encoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Optimum/encoder_model.onnx"), providers=providers)
    # caricamento decoder session
    decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers)
    #prepariamo gli input dell'encoder
    inputEncoder = tokenizer(text, return_tensors='pt')
    encoder_input_ids = inputEncoder.input_ids.numpy()
    encoder_attention_mask = inputEncoder.attention_mask.numpy()
    #esecuzione dell'encoder
    encoderOuput = encoder_session.run(["last_hidden_state"], {"input_ids": encoder_input_ids, "attention_mask": encoder_attention_mask})

    # prepariamo gli input del decoder
    decoder_input_ids = torch.tensor([[0]], dtype=torch.int64).numpy()
    out = -1
    result = []
    encoder_input_ids_length = len(encoder_input_ids[0])

    input_feed = {"input_ids": decoder_input_ids,
                 "encoder_hidden_states": encoderOuput[0],
                 "encoder_attention_mask": encoder_attention_mask,
                 "use_cache_branch": torch.tensor([False], dtype=torch.bool).numpy()}
    for i in range(32):
        input_feed["past_key_values."+str(i)+".decoder.key"] = torch.zeros(1, 16, 0, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".decoder.value"] = torch.zeros(1, 16, 0, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.key"] = torch.zeros(1, 16, encoder_input_ids_length, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.value"] = torch.zeros(1, 16, encoder_input_ids_length, 128, dtype=torch.float32).numpy()

    output_names = ["logits"]
    for i in range(32):
        output_names.append("present."+str(i)+".decoder.key")
        output_names.append("present."+str(i)+".decoder.value")
        output_names.append("present."+str(i)+".encoder.key")
        output_names.append("present."+str(i)+".encoder.value")

    # esecuzione del decoder senza cache
    initialDecoderOutput = decoder_session.run(output_names, input_feed)
    decoderOutput = initialDecoderOutput

    test = initialDecoderOutput[0][0][0]
    out = test.argmax()
    result.append(out)
    #prepariamo gli input del decoder per la prossima iterazione
    decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
    print(tokenizer.decode(result))  # _convert_id_to_token(out)

    while(out != 2):
        input_feed = {"input_ids": decoder_input_ids,
                     "encoder_hidden_states": encoderOuput[0],
                     "encoder_attention_mask": encoder_attention_mask,
                     "use_cache_branch": torch.tensor([True], dtype=torch.bool).numpy()}
        count = 1
        for i in range(32):
            input_feed["past_key_values."+str(i)+".decoder.key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".decoder.value"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[count]
            count = count+1

        # esecuzione del decoder senza cache
        decoderOutput = decoder_session.run(output_names, input_feed)

        test = decoderOutput[0][0][0]
        out = test.argmax()
        result.append(out)
        #prepariamo gli input del decoder per la prossima iterazione
        decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
        print(tokenizer.decode(result))  # _convert_id_to_token(out)



def onnx_execution_madlad_cache_test(text, tgt_lang, encoder_path="onnx/Madlad/Optimum_Cache_Optimized/encoder_model.onnx",
                                     decoder_path="onnx/Madlad/Optimum_Cache_Optimized/decoder_with_past_model.onnx",
                                     encoder_session=None, decoder_session=None, initializer_session=None, log=True):
    text = "<2"+tgt_lang+"> "+text
    model_name = 'jbochi/madlad400-3b-mt'
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    # caricamento encoder session
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',
    if(encoder_session is None):
        #encoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Script/Madlad_encoder.onnx"))
        #encoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Optimum/encoder_model.onnx"), providers=providers)
        #encoder_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Optimum_Cache_Optimized/QuantizeDynamic/Madlad_encoder_fp16_quantized.onnx"), providers=providers)
        encoder_session = onnxruntime.InferenceSession(Path(encoder_path), providers=providers)
    # caricamento decoder session
    if(decoder_session is None):
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers)
    # caricamento cache initializer session
    if(initializer_session is None):
        initializer_session = onnxruntime.InferenceSession(Path("onnx/Madlad/Optimum_Cache_Optimized/QuantizeDynamic/cache_initializer/Cache_initializer_quantized.onnx"), providers=providers)
    #prepariamo gli input dell'encoder
    inputEncoder = tokenizer(text, max_length=128, padding='max_length', return_tensors='pt')
    encoder_input_ids = inputEncoder.input_ids.numpy()
    encoder_attention_mask = inputEncoder.attention_mask.numpy()
    #esecuzione dell'encoder
    encoderOuput = encoder_session.run(["last_hidden_state"], {"input_ids": encoder_input_ids, "attention_mask": encoder_attention_mask})

    # prepariamo gli input del decoder
    decoder_input_ids = torch.tensor([[0]], dtype=torch.int64).numpy()
    out = -1
    result = []
    encoder_input_ids_length = len(encoder_input_ids[0])

    input_feed = {"input_ids": decoder_input_ids,
                 "encoder_hidden_states": encoderOuput[0],
                 "encoder_attention_mask": encoder_attention_mask,
                 "use_cache_branch": torch.tensor([False], dtype=torch.bool).numpy()}
    for i in range(32):
        input_feed["past_key_values."+str(i)+".decoder.key"] = torch.zeros(1, 16, 0, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".decoder.value"] = torch.zeros(1, 16, 0, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.key"] = torch.zeros(1, 16, encoder_input_ids_length, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.value"] = torch.zeros(1, 16, encoder_input_ids_length, 128, dtype=torch.float32).numpy()

    output_names = []
    for i in range(32):
        output_names.append("present."+str(i)+".encoder.key")
        output_names.append("present."+str(i)+".encoder.value")

    # esecuzione del cache initializer
    initialDecoderOutput = initializer_session.run(output_names, {"encoder_hidden_states": encoderOuput[0]})

    #decoderOutput = initialDecoderOutput

    #prima esecuzione usando solo il decoder con past
    output_names = ["logits"]
    for i in range(32):
        output_names.append("present."+str(i)+".decoder.key")
        output_names.append("present."+str(i)+".decoder.value")

    input_feed = {"input_ids": decoder_input_ids,
                     "encoder_hidden_states": encoderOuput[0],
                     "encoder_attention_mask": encoder_attention_mask}
    count = 0
    for i in range(32):
        input_feed["past_key_values."+str(i)+".decoder.key"] = torch.zeros(1, 16, 0, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".decoder.value"] = torch.zeros(1, 16, 0, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[count]
        count = count+1

    decoderOutput = decoder_session.run(output_names, input_feed)

    test = decoderOutput[0][0][0]
    out = test.argmax()
    result.append(out)
    #prepariamo gli input del decoder per la prossima iterazione
    decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
    if(log):
        print(tokenizer.decode(result))  # _convert_id_to_token(out)

    while(out != 2):
        input_feed = {"input_ids": decoder_input_ids,
                     "encoder_hidden_states": encoderOuput[0],
                     "encoder_attention_mask": encoder_attention_mask}
        count = 1
        initializer_count = 0
        for i in range(32):
            input_feed["past_key_values."+str(i)+".decoder.key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".decoder.value"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1
            input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1

        # esecuzione del decoder con cache
        decoderOutput = decoder_session.run(output_names, input_feed)

        test = decoderOutput[0][0][0]
        out = test.argmax()
        result.append(out)
        #prepariamo gli input del decoder per la prossima iterazione
        decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
        if(log):
            print(tokenizer.decode(result))  # _convert_id_to_token(out)

    return tokenizer.decode(result)


def onnx_execution_madlad_cache_reduced_ram(text, tgt_lang, encoder_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/encoder_model.onnx",
                                     decoder_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/decoder_model.onnx",
                                     initializer_path="onnx/Madlad/Optimum_Cache_Optimized/cache_initializer.onnx",
                                     embed_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/madlad_embed.onnx",
                                     encoder_session:onnxruntime.InferenceSession|None=None,
                                     decoder_session:onnxruntime.InferenceSession|None=None,
                                     initializer_session:onnxruntime.InferenceSession|None=None,
                                     embed_session:onnxruntime.InferenceSession|None=None,
                                     log=True, profiling=False, cacheResults=False):
    init_time = time.time()
    embed_time_count = 0
    encoder_time_count = 0
    decoder_time_count = 0
    initializer_time_count = 0
    text = "<2"+tgt_lang+"> "+text
    model_name = 'jbochi/madlad400-3b-mt'
    tokenizer: T5Tokenizer = T5Tokenizer.from_pretrained(model_name)

    if(encoder_session is not None):
        encoder_path = encoder_session._model_path

    if(decoder_session is not None):
        decoder_path = decoder_session._model_path

    if(initializer_session is not None):
        initializer_path = initializer_session._model_path

    if(embed_session is not None):
        embed_path = embed_session._model_path

    if(cacheResults):
        key = translation_cache.make_cache_key(text, tgt_lang, encoder_path, decoder_path, initializer_path, embed_path)

        cached = translation_cache.get(key)
        if cached is not None:
            return cached
    
    # caricamento encoder session
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED    #ORT_DISABLE_ALL
    sess_options.enable_profiling = profiling
    if(embed_session is None):
        embed_session = onnxruntime.InferenceSession(Path(embed_path), sess_options=sess_options, providers=providers)
    if(encoder_session is None):
        encoder_session = onnxruntime.InferenceSession(Path(encoder_path), sess_options=sess_options, providers=providers)
    # caricamento decoder session
    if(decoder_session is None):
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), sess_options=sess_options, providers=providers)
    # caricamento cache initializer session
    if(initializer_session is None):
        initializer_session = onnxruntime.InferenceSession(Path(initializer_path), sess_options=sess_options, providers=providers)
    #prepariamo gli input dell'encoder
    inputEncoder = tokenizer(text, max_length=512, return_tensors='pt')
    encoder_input_ids = inputEncoder.input_ids.numpy()
    encoder_attention_mask = inputEncoder.attention_mask.numpy()
    #esecuzione dell'encoder
    embed_time = time.time()
    embedOuput = embed_session.run(["embed_matrix"], {"input_ids": encoder_input_ids})
    embed_time_count = time.time() - embed_time
    encoder_time = time.time()
    encoderOuput = encoder_session.run(["last_hidden_state"], {"input_ids": encoder_input_ids, "attention_mask": encoder_attention_mask, "embed_matrix": embedOuput[0]})
    encoder_time_count = time.time() - encoder_time

    # prepariamo gli input del decoder
    decoder_input_ids = torch.tensor([[0]], dtype=torch.int64).numpy()
    out = -1
    result = []

    output_names = []
    for i in range(32):
        output_names.append("present."+str(i)+".encoder.key")
        output_names.append("present."+str(i)+".encoder.value")

    # esecuzione del cache initializer
    initializer_time = time.time()
    initialDecoderOutput = initializer_session.run(output_names, {"encoder_hidden_states": encoderOuput[0]})  #
    initializer_time_count = time.time() - initializer_time
    #decoderOutput = initialDecoderOutput

    #prima esecuzione usando solo il decoder con past
    embed_time = time.time()
    embedOuput = embed_session.run(["embed_matrix"], {"input_ids": decoder_input_ids})
    embed_time_count = embed_time_count + (time.time() - embed_time)
    output_names = ["logits"]
    for i in range(32):
        output_names.append("present."+str(i)+".decoder.key")
        output_names.append("present."+str(i)+".decoder.value")

    input_feed = {"input_ids": decoder_input_ids,
                  "embed_matrix": embedOuput[0],
                  #"encoder_hidden_states": encoderOuput[0],
                  "encoder_attention_mask": encoder_attention_mask}
    count = 0
    for i in range(32):
        input_feed["past_key_values."+str(i)+".decoder.key"] = torch.zeros(1, 16, 0, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".decoder.value"] = torch.zeros(1, 16, 0, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[count]
        count = count+1

    decoder_time = time.time()
    decoderOutput = decoder_session.run(output_names, input_feed)
    decoder_time_count = time.time() - decoder_time

    test = decoderOutput[0][0][0]
    out = test.argmax()
    result.append(out)
    #prepariamo gli input del decoder per la prossima iterazione
    decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
    if(log):
        print(tokenizer.decode(result))  # _convert_id_to_token(out)

    while(out != 2):
        if(len(result) >= len(encoder_input_ids[0])*30):
            print("Decoder timeout")
            raise Exception("Decoder timeout")
        
        embed_time = time.time()
        embedOuput = embed_session.run(["embed_matrix"], {"input_ids": decoder_input_ids})
        embed_time_count = embed_time_count + (time.time() - embed_time)
        input_feed = {"input_ids": decoder_input_ids,
                      "embed_matrix": embedOuput[0],
                      #"encoder_hidden_states": encoderOuput[0],
                      "encoder_attention_mask": encoder_attention_mask}
        count = 1
        initializer_count = 0
        for i in range(32):
            input_feed["past_key_values."+str(i)+".decoder.key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".decoder.value"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1
            input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1

        # esecuzione del decoder con cache
        decoder_time = time.time()
        decoderOutput = decoder_session.run(output_names, input_feed)
        decoder_time_count = decoder_time_count + (time.time() - decoder_time)

        test = decoderOutput[0][0][0]
        out = test.argmax()
        result.append(out)
        #prepariamo gli input del decoder per la prossima iterazione
        decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
        if(log):
            print(tokenizer.decode(result)+"\n")  # _convert_id_to_token(out)

    if(log):
        print("Execution done in: " + str(time.time() - init_time) + " s")
        print("Execution embed done in: " + str(embed_time_count) + " s")
        print("Execution encoder done in: " + str(encoder_time_count) + " s")
        print("Execution decoder done in: " + str(decoder_time_count) + " s")
        print("Execution cache initializer done in: " + str(initializer_time_count) + " s")
    
    out_text = tokenizer.decode(result)

    if(cacheResults):
        translation_cache.set(key, out_text)

    return out_text


def onnx_execution_nllb_cache_test(text, src_lang, tgt_lang, encoder_path="onnx/NLLBOptimum/encoder_model.onnx",
                                     decoder_path="onnx/NLLBOptimum/decoder_with_past_model.onnx",
                                     encoder_session=None, decoder_session=None, initializer_session=None, log=True):
    tokenizer = NllbTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang=src_lang, tgt_lang=tgt_lang)
    # encoder session loading
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',
    if(encoder_session is None):
        encoder_session = onnxruntime.InferenceSession(Path(encoder_path), providers=providers)
    # decoder session loading
    if(decoder_session is None):
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers)
    # cache initializer session loading
    if(initializer_session is None):
        #initializer_session = onnxruntime.InferenceSession(Path("onnx/NLLBOptimum/Optimized/NLLB_cache_initializer.onnx"), providers=providers)
        initializer_session = onnxruntime.InferenceSession(Path("onnx/NLLBOptimum/Optimized/Quantized/NLLB_cache_initializer_quantized.onnx"), providers=providers)
    #
    inputEncoder = tokenizer(text, return_tensors='pt')
    encoder_input_ids = inputEncoder.input_ids.numpy()
    encoder_attention_mask = inputEncoder.attention_mask.numpy()
    #esecuzione dell'encoder
    encoderOuput = encoder_session.run(["last_hidden_state"], {"input_ids": encoder_input_ids, "attention_mask": encoder_attention_mask})

    # we prepare the encoder inputs
    decoder_input_ids = torch.tensor([[2]], dtype=torch.int64).numpy()
    out = -1
    result = []
    encoder_input_ids_length = len(encoder_input_ids[0])

    input_feed = {"input_ids": decoder_input_ids,
                 "encoder_hidden_states": encoderOuput[0],
                 "encoder_attention_mask": encoder_attention_mask,
                 "use_cache_branch": torch.tensor([False], dtype=torch.bool).numpy()}
    for i in range(12):
        input_feed["past_key_values."+str(i)+".decoder.key"] = torch.zeros(1, 16, 0, 64, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".decoder.value"] = torch.zeros(1, 16, 0, 64, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.key"] = torch.zeros(1, 16, encoder_input_ids_length, 64, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.value"] = torch.zeros(1, 16, encoder_input_ids_length, 64, dtype=torch.float32).numpy()

    output_names = []
    for i in range(12):
        output_names.append("present."+str(i)+".encoder.key")
        output_names.append("present."+str(i)+".encoder.value")

    # cache initializer execution
    initialDecoderOutput = initializer_session.run(output_names, {"encoder_hidden_states": encoderOuput[0]})

    #first execution of the decoder with input eos
    output_names = ["logits"]
    for i in range(12):
        output_names.append("present."+str(i)+".decoder.key")
        output_names.append("present."+str(i)+".decoder.value")

    input_feed = {"input_ids": decoder_input_ids,
                     "encoder_attention_mask": encoder_attention_mask}
    count = 0
    for i in range(12):
        input_feed["past_key_values."+str(i)+".decoder.key"] = torch.zeros(1, 16, 0, 64, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".decoder.value"] = torch.zeros(1, 16, 0, 64, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[count]
        count = count+1

    decoderOutput = decoder_session.run(output_names, input_feed)

    #second execution of the decoder with input the language code
    decoder_input_ids = torch.tensor([[tokenizer.convert_tokens_to_ids(tgt_lang)]], dtype=torch.int64).numpy()
    input_feed = {"input_ids": decoder_input_ids,
                     "encoder_attention_mask": encoder_attention_mask}
    count = 1
    initializer_count = 0
    for i in range(12):
        input_feed["past_key_values."+str(i)+".decoder.key"] = decoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".decoder.value"] = decoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[initializer_count]
        initializer_count = initializer_count+1
        input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[initializer_count]
        initializer_count = initializer_count+1

    decoderOutput = decoder_session.run(output_names, input_feed)


    test = decoderOutput[0][0][0]
    out = test.argmax()
    result.append(out)
    #second execution of the decoder with input the language code
    decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #we use the result as the only input_id of the next iteration
    if(log):
        print(tokenizer.decode(result))

    while(out != 2):
        input_feed = {"input_ids": decoder_input_ids,
                     "encoder_attention_mask": encoder_attention_mask}
        count = 1
        initializer_count = 0
        for i in range(12):
            input_feed["past_key_values."+str(i)+".decoder.key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".decoder.value"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1
            input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1

        # esecuzione del decoder con cache
        decoderOutput = decoder_session.run(output_names, input_feed)

        test = decoderOutput[0][0][0]
        out = test.argmax()
        result.append(out)
        #prepariamo gli input del decoder per la prossima iterazione
        decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
        if(log):
            print(tokenizer.decode(result))  # _convert_id_to_token(out)

    return tokenizer.decode(result)


def onnx_execution_nllb_cache_reduced_ram(text, src_lang, tgt_lang, encoder_path="onnx/NLLBOptimum/ReducedRam/Quantized/4bit_HQQ/nllb_encoder_4bit.onnx",
                                     decoder_path="onnx/NLLBOptimum/ReducedRam/Quantized/4bit_HQQ/nllb_decoder_4bit.onnx",
                                     initializer_path="onnx/NLLBOptimum/ReducedRam/Quantized/4bit_HQQ/nllb_cache_initializer_4bit.onnx",
                                     embed_path="onnx/NLLBOptimum/ReducedRam/Quantized/4bit_HQQ/nllb_embed_and_lm_head_4bit.onnx",
                                     encoder_session=None, decoder_session=None, initializer_session=None, embed_and_lm_head_session=None, log=True):
    #tokenizer loading
    tokenizer = NllbTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang=src_lang, tgt_lang=tgt_lang)
    # encoder session loading
    providers = ['CPUExecutionProvider']
    if(encoder_session is None):
        encoder_session = onnxruntime.InferenceSession(Path(encoder_path), providers=providers)
    # decoder session loading
    if(decoder_session is None):
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers)
    # cache initializer session loading
    if(initializer_session is None):
        #initializer_session = onnxruntime.InferenceSession(Path("onnx/NLLBOptimum/Optimized/NLLB_cache_initializer.onnx"), providers=providers)
        #initializer_session = onnxruntime.InferenceSession(Path("onnx/NLLBOptimum/Optimized/Quantized/NLLB_cache_initializer_quantized.onnx"), providers=providers)
        initializer_session = onnxruntime.InferenceSession(Path(initializer_path), providers=providers)
    # embed_and_lm_head session loading
    if(embed_and_lm_head_session is None):
        #embed_and_lm_head_session = onnxruntime.InferenceSession(Path("onnx/NLLBOptimum/Optimized/ReducedRAM/nllb_embed_and_lm_head_if3.onnx"), providers=providers)
        #embed_and_lm_head_session = onnxruntime.InferenceSession(Path("onnx/NLLBOptimum/Optimized/ReducedRAM/Quantized/nllb_embed_and_lm_head_if2.onnx"), providers=providers)
        embed_and_lm_head_session = onnxruntime.InferenceSession(Path(embed_path), providers=providers)

    # we prepare the embed inputs
    inputEncoder = tokenizer(text, return_tensors='pt')
    encoder_input_ids = inputEncoder.input_ids.numpy()
    empty_pre_logits = torch.zeros(0, 1, 1024, dtype=torch.float32).numpy()
    empty_input_ids = torch.zeros(0, 4, dtype=torch.int64).numpy()
    # embed execution
    embedOuput = embed_and_lm_head_session.run(["embed_matrix"], {"use_lm_head": torch.tensor([False], dtype=torch.bool).numpy(),
                                                                  "input_ids": encoder_input_ids, "pre_logits": empty_pre_logits})

    # we prepare the encoder inputs
    encoder_attention_mask = inputEncoder.attention_mask.numpy()
    # encoder execution
    encoderOuput = encoder_session.run(["last_hidden_state"], {"input_ids": encoder_input_ids, "attention_mask": encoder_attention_mask,
                                                               "embed_matrix": embedOuput[0]})

    # we prepare the decoder inputs
    decoder_input_ids = torch.tensor([[2]], dtype=torch.int64).numpy()
    out = -1
    result = []

    output_names = []
    for i in range(12):
        output_names.append("present."+str(i)+".encoder.key")
        output_names.append("present."+str(i)+".encoder.value")

    # cache initializer execution
    initialDecoderOutput = initializer_session.run(output_names, {"encoder_hidden_states": encoderOuput[0]})

    # first execution of the decoder with input eos
    output_names = ["pre_logits"]
    for i in range(12):
        output_names.append("present."+str(i)+".decoder.key")
        output_names.append("present."+str(i)+".decoder.value")

    embedOuput = embed_and_lm_head_session.run(["embed_matrix"], {"use_lm_head": torch.tensor([False], dtype=torch.bool).numpy(),
                                                                  "input_ids": decoder_input_ids, "pre_logits": empty_pre_logits})

    input_feed = {"input_ids": decoder_input_ids,
                  "embed_matrix": embedOuput[0],
                  #"encoder_hidden_states": encoderOuput[0],
                  "encoder_attention_mask": encoder_attention_mask}
    count = 0
    for i in range(12):
        input_feed["past_key_values."+str(i)+".decoder.key"] = torch.zeros(1, 16, 0, 64, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".decoder.value"] = torch.zeros(1, 16, 0, 64, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[count]
        count = count+1

    decoderOutput = decoder_session.run(output_names, input_feed)

    # second execution of the decoder with input the language code
    decoder_input_ids = torch.tensor([[tokenizer.convert_tokens_to_ids(tgt_lang)]], dtype=torch.int64).numpy()

    embedOuput = embed_and_lm_head_session.run(["embed_matrix"], {"use_lm_head": torch.tensor([False], dtype=torch.bool).numpy(),
                                                                  "input_ids": decoder_input_ids, "pre_logits": empty_pre_logits})

    input_feed = {"input_ids": decoder_input_ids,
                  "embed_matrix": embedOuput[0],
                  #"encoder_hidden_states": encoderOuput[0],
                  "encoder_attention_mask": encoder_attention_mask}
    count = 1
    initializer_count = 0
    for i in range(12):
        input_feed["past_key_values."+str(i)+".decoder.key"] = decoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".decoder.value"] = decoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[initializer_count]
        initializer_count = initializer_count+1
        input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[initializer_count]
        initializer_count = initializer_count+1

    decoderOutput = decoder_session.run(output_names, input_feed)
    logitsOutput = embed_and_lm_head_session.run(["logits"], {"use_lm_head": torch.tensor([True], dtype=torch.bool).numpy(),
                                                                  "input_ids": empty_input_ids, "pre_logits": decoderOutput[0]})


    test = logitsOutput[0][0][0]
    out = test.argmax()
    result.append(out)
    # we prepare the decoder inputs for the next iteration
    decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  # we use the result as the only input_id of the next iteration (previous results are useless with kv cache)
    if(log):
        print(tokenizer.decode(result))

    while(out != 2):
        embedOuput = embed_and_lm_head_session.run(["embed_matrix"], {"use_lm_head": torch.tensor([False], dtype=torch.bool).numpy(),
                                                                  "input_ids": decoder_input_ids, "pre_logits": empty_pre_logits})
        input_feed = {"input_ids": decoder_input_ids,
                      "embed_matrix": embedOuput[0],
                      "encoder_attention_mask": encoder_attention_mask}
        count = 1
        initializer_count = 0
        for i in range(12):
            input_feed["past_key_values."+str(i)+".decoder.key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".decoder.value"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1
            input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[initializer_count]
            initializer_count = initializer_count+1

        # execution of the decoder with cache
        decoderOutput = decoder_session.run(output_names, input_feed)
        # execution of the lm_head
        logitsOutput = embed_and_lm_head_session.run(["logits"], {"use_lm_head": torch.tensor([True], dtype=torch.bool).numpy(),
                                                                  "input_ids": empty_input_ids, "pre_logits": decoderOutput[0]})

        test = logitsOutput[0][0][0]
        out = test.argmax()
        result.append(out)
        # we prepare the decoder inputs for the next iteration
        decoder_input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  # we use the result as the only input_id of the next iteration (previous results are useless with kv cache)
        if(log):
            print(tokenizer.decode(result))

    return tokenizer.decode(result)



def onnx_execution_gemma3_cache_demo():
    # 1. Load config, processor, and model
    path_to_model = "./gemma-3-1b-it-ONNX"
    config = AutoConfig.from_pretrained(path_to_model)
    tokenizer: GemmaTokenizer = AutoTokenizer.from_pretrained(path_to_model)
    decoder_session = onnxruntime.InferenceSession(f"{path_to_model}/onnx/model.onnx")

    ## Set config values
    num_key_value_heads = config.num_key_value_heads
    head_dim = config.head_dim
    num_hidden_layers = config.num_hidden_layers
    eos_token_id = 106 # 106 is for <end_of_turn>

    # 2. Prepare inputs
    ## Create input messages
    messages = [
        { "role": "system", "content": "You are a helpful assistant." },
        { "role": "user", "content": "Write me a poem about Machine Learning." },
    ]

    ## Apply tokenizer
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="np")

    ## Prepare decoder inputs
    batch_size = inputs['input_ids'].shape[0]
    past_key_values = {
        f'past_key_values.{layer}.{kv}': np.zeros([batch_size, num_key_value_heads, 0, head_dim], dtype=np.float32)
        for layer in range(num_hidden_layers)
        for kv in ('key', 'value')
    }
    input_ids = inputs['input_ids']
    position_ids = np.tile(np.arange(1, input_ids.shape[-1] + 1), (batch_size, 1))

    # 3. Generation loop
    max_new_tokens = 1024
    generated_tokens = np.array([[]], dtype=np.int64)
    for i in range(max_new_tokens):
        logits, *present_key_values = decoder_session.run(None, dict(
            input_ids=input_ids,
            position_ids=position_ids,
            **past_key_values,
        ))

        ## Update values for next generation loop
        input_ids = logits[:, -1].argmax(-1, keepdims=True)
        position_ids = position_ids[:, -1:] + 1
        for j, key in enumerate(past_key_values):
            past_key_values[key] = present_key_values[j]

        generated_tokens = np.concatenate([generated_tokens, input_ids], axis=-1)
        if (input_ids == eos_token_id).all():
            break

        ## (Optional) Streaming
        print(tokenizer.decode(input_ids[0]), end='', flush=True)
    print()

    # 4. Output result
    print(tokenizer.batch_decode(generated_tokens))


def onnx_execution_gemma3_cache(text, src_lang, tgt_lang,
                                     decoder_path="onnx/Gemma3/Onnx_q4_0/model.onnx",
                                     decoder_session=None, log=True, cacheResults=False):
    #command = "Translate from "+ src_lang +" to "+ tgt_lang +", respond with only the best translation: "
    #text = command + text
    decoder_time = 0
    model_name = 'google/gemma-3-4b-it-qat-int4-unquantized'
    tokenizer: GemmaTokenizer = AutoTokenizer.from_pretrained(model_name)
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',

    messages = [
        { "role": "system", "content": "Translate from "+src_lang+" to "+tgt_lang+", respond with only the most accurate translation." },
        { "role": "user", "content": text },
    ]

    if(decoder_session is not None):
        decoder_path = decoder_session._model_path

    if(cacheResults):
        key = translation_cache.make_cache_key_gen(text, src_lang, tgt_lang, decoder_path)

        cached = translation_cache.get(key)
        if cached is not None:
            return cached

    # caricamento decoder session
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED    #ORT_DISABLE_ALL
    if(decoder_session is None):
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers, sess_options=sess_options)    

    # vars initialization
    init_time = time.time()
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    output_names = ["logits"]
    for i in range(34):
        output_names.append("present."+str(i)+".key")
        output_names.append("present."+str(i)+".value")

    out = -1
    result = []

    # prepariamo gli input del decoder
    input = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="np")    #tokenizer(text, return_tensors='np')
    input_ids: np.ndarray = input.input_ids
    attention_mask: np.ndarray = input.attention_mask
    total_input_len = len(attention_mask[0])
    input_feed = {"input_ids": input_ids, "attention_mask": attention_mask}
    for i in range(34):
        input_feed["past_key_values."+str(i)+".key"] = torch.zeros(1, 4, 0, 256, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".value"] = torch.zeros(1, 4, 0, 256, dtype=torch.float32).numpy()

    while(out != eot_id):
        # esecuzione del decoder con cache
        d_time = time.time()
        decoderOutput = decoder_session.run(output_names, input_feed)
        decoder_time = decoder_time + (time.time() - d_time)

        total_input_len = total_input_len + 1
        logits = decoderOutput[0][0][-1]  
        out = logits.argmax()
        if(out == eot_id): break
        result.append(out)
        if(log):
            #print(tokenizer.decode(result))
            print(tokenizer.decode(out), end="", flush=True)  # _convert_id_to_token(out)

        #prepariamo gli input del decoder per la prossima iterazione
        input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
        attention_mask = torch.ones(1, total_input_len, dtype=torch.int64).numpy()
        input_feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        count = 1
        for i in range(34):
            input_feed["past_key_values."+str(i)+".key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".value"] = decoderOutput[count]
            count = count+1

    if(log): 
        print()
        print("Execution done in: " + str(time.time() - init_time) + " s")
        print("Execution of decoder done in: " + str(decoder_time) + " s")

    out_text = tokenizer.decode(result)
    if(cacheResults):
        translation_cache.set(key, out_text)
    return out_text


def onnx_execution_translate_gemma_cache(text, src_lang, tgt_lang,
                                     decoder_path="onnx/Madlad/Optimum_Cache_Optimized/decoder_with_past_model.onnx",
                                     decoder_session=None, log=True, cacheResults=False):
    #command = "Translate from "+ src_lang +" to "+ tgt_lang +", respond with only the best translation: "
    #text = command + text
    decoder_time = 0
    model_name = 'google/translategemma-4b-it'
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_name)
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": src_lang,
                    "target_lang_code": tgt_lang,
                    "text": text,
                }
            ],
        }
    ]

    if(decoder_session is not None):
        decoder_path = decoder_session._model_path

    if(cacheResults):
        key = translation_cache.make_cache_key_gen(text, src_lang, tgt_lang, decoder_path)

        cached = translation_cache.get(key)
        if cached is not None:
            return cached

    # caricamento decoder session
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED    #ORT_DISABLE_ALL
    if(decoder_session is None):
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers, sess_options=sess_options)    

    # vars initialization
    init_time = time.time()
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    output_names = ["logits"]
    for i in range(34):
        output_names.append("present."+str(i)+".key")
        output_names.append("present."+str(i)+".value")

    out = -1
    result = []

    # prepariamo gli input del decoder
    input = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="np")    #tokenizer(text, return_tensors='np')
    input_ids: np.ndarray = input.input_ids
    attention_mask: np.ndarray = input.attention_mask
    #print(input_ids)
    #print(attention_mask)
    #print(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False))
    total_input_len = len(attention_mask[0])
    input_feed = {"input_ids": input_ids, "attention_mask": attention_mask}
    for i in range(34):
        input_feed["past_key_values."+str(i)+".key"] = torch.zeros(1, 4, 0, 256, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".value"] = torch.zeros(1, 4, 0, 256, dtype=torch.float32).numpy()

    while(out != eot_id):
        # esecuzione del decoder con cache
        d_time = time.time()
        decoderOutput = decoder_session.run(output_names, input_feed)
        decoder_time = decoder_time + (time.time() - d_time)

        total_input_len = total_input_len + 1
        logits = decoderOutput[0][0][-1]  
        out = logits.argmax()
        if(out == eot_id): break
        result.append(out)
        if(log):
            #print(tokenizer.decode(result))
            print(tokenizer.decode(out), end="", flush=True)  # _convert_id_to_token(out)

        #prepariamo gli input del decoder per la prossima iterazione
        input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
        attention_mask = torch.ones(1, total_input_len, dtype=torch.int64).numpy()
        input_feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        count = 1
        for i in range(34):
            input_feed["past_key_values."+str(i)+".key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".value"] = decoderOutput[count]
            count = count+1

    if(log): 
        print()
        print("Execution done in: " + str(time.time() - init_time) + " s")
        print("Execution of decoder done in: " + str(decoder_time) + " s")

    out_text = tokenizer.decode(result)
    if(cacheResults):
        translation_cache.set(key, out_text)
    return out_text



def onnx_execution_hy_cache(text, src_lang, tgt_lang,
                                     decoder_path="onnx/HY-MT/Optimum_Cache_Optimized/model.onnx",
                                     decoder_session=None, log=True, cacheResults=False):
    #command = "Translate from "+ src_lang +" to "+ tgt_lang +", respond with only the best translation: "
    #text = command + text
    num_layers = 32
    decoder_time = 0
    model_name = 'tencent/HY-MT1.5-1.8B'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    providers = ['CPUExecutionProvider']  # 'ROCMExecutionProvider',

    if(src_lang != "Chinese"):
        messages = [{
            "role": "user",
            "content": "Translate the following segment into "+tgt_lang+", without additional explanation.\n\n"+text
        }]
    else:
        messages = [{
            "role": "user",
            "content": "将以下文本翻译为"+tgt_lang+"，注意只需要输出翻译后的结果，不要额外解释：\n\n"+text    #the target language must be written in Chinese
        }]

    if(decoder_session is not None):
        decoder_path = decoder_session._model_path

    if(cacheResults):
        key = translation_cache.make_cache_key_gen(text, src_lang, tgt_lang, decoder_path)

        cached = translation_cache.get(key)
        if cached is not None:
            return cached

    # caricamento decoder session
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED   
    #sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    if(decoder_session is None):
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers, sess_options=sess_options)
    
    input_names = []
    for input in decoder_session.get_inputs():
        input_names.append(input.name)

    # vars initialization
    init_time = time.time()
    is_using_position_ids = True if "position_ids" in input_names else False
    eot_id = tokenizer.convert_tokens_to_ids("<｜hy_place▁holder▁no▁2｜>")
    output_names = ["logits"]
    for i in range(num_layers):
        output_names.append("present."+str(i)+".key")
        output_names.append("present."+str(i)+".value")

    out = -1
    result = []

    # prepariamo gli input del decoder
    input = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="np")    #tokenizer(text, return_tensors='np')
    input_ids: np.ndarray = input.input_ids
    attention_mask: np.ndarray = input.attention_mask
    #print(input_ids)
    #print(attention_mask)
    #print(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False))
    #print()
    total_input_len = len(attention_mask[0])
    input_feed = {"input_ids": input_ids, "attention_mask": attention_mask}
    if(is_using_position_ids): input_feed["position_ids"] = np.arange(total_input_len).reshape(1, total_input_len)
    for i in range(num_layers):
        input_feed["past_key_values."+str(i)+".key"] = torch.zeros(1, 4, 0, 128, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".value"] = torch.zeros(1, 4, 0, 128, dtype=torch.float32).numpy()

    while(out != eot_id):
        # esecuzione del decoder con cache
        d_time = time.time()
        decoderOutput = decoder_session.run(output_names, input_feed)
        decoder_time = decoder_time + (time.time() - d_time)

        total_input_len = total_input_len + 1
        logits = decoderOutput[0][0][-1] 
        out = logits.argmax()
        if(out == eot_id): break
        result.append(out)

        if(log):
            #print(tokenizer.decode(result))
            print(tokenizer.decode(out), end="", flush=True)  # _convert_id_to_token(out)

        #prepariamo gli input del decoder per la prossima iterazione
        input_ids = torch.tensor([[out]], dtype=torch.int64).numpy()  #si usa il risultato come unico input_id della prossima iterazione
        attention_mask = torch.ones(1, total_input_len, dtype=torch.int64).numpy()
        input_feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if(is_using_position_ids): input_feed["position_ids"] = np.array([[total_input_len-1]])
        count = 1
        for i in range(num_layers):
            input_feed["past_key_values."+str(i)+".key"] = decoderOutput[count]
            count = count+1
            input_feed["past_key_values."+str(i)+".value"] = decoderOutput[count]
            count = count+1

    if(log): 
        print()
        print("Execution done in: " + str(time.time() - init_time) + " s")
        print("Execution of decoder done in: " + str(decoder_time) + " s")

    out_text = tokenizer.decode(result)
    if(cacheResults):
        translation_cache.set(key, out_text)
    return out_text


def execute_decoder_only_hf(text, src_lang, tgt_lang,
                    model_name="tencent/HY-MT1.5-1.8B",
                    decoder_session: AutoModelForCausalLM | None = None, quantized=False, log=True, cacheResults=False):
    
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_name)

    if(src_lang != "Chinese"):
        messages = [{
            "role": "user",
            "content": "Translate the following segment into "+tgt_lang+", without additional explanation.\n\n"+text
        }]
    else:
        messages = [{
            "role": "user",
            "content": "将以下文本翻译为"+tgt_lang+"，注意只需要输出翻译后的结果，不要额外解释：\n\n"+text    #the target language must be written in Chinese
        }]

    if(cacheResults):
        key = translation_cache.make_cache_key_gen(text, src_lang, tgt_lang, "transformers-inference-"+model_name)

        cached = translation_cache.get(key)
        if cached is not None:
            return cached

    # caricamento decoder session
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED   
    #sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    if(decoder_session is None):
        cfg=AutoConfig.from_pretrained(model_name, trust_remote_code=True)

        if(quantized):
            quant_config = GPTQConfigDict.from_dict(cfg.quantization_config)
            quant_config.act_group_aware = False

            cfg.quantization_config = quant_config   # avoid conflict with desc_act=True
            cfg.use_cache = True
        decoder_session: HunYuanDenseV1ForCausalLM = HunYuanDenseV1ForCausalLM.from_pretrained(model_name, config=cfg, trust_remote_code=True, dtype="auto", attn_implementation="eager")  #attn_implementation="eager"
        decoder_session.eval()

    tokenized_chat = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_tensors="pt"
    )

    init_time=time.time()
    generation_config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        max_new_tokens=2048, 
        eos_token_id=120020,
        pad_token_id=120002,
    )
    outputs = decoder_session.generate(tokenized_chat.to(decoder_session.device), max_new_tokens=2048, generation_config=generation_config, use_model_defaults=False, trust_remote_code=True)        

    out_text = tokenizer.decode(outputs[0])

    out_text = out_text.split("<｜hy_place▁holder▁no▁8｜>", 1)[1] \
                .split("<｜hy_place▁holder▁no▁2｜>", 1)[0] \
                .strip()

    if(log):
        print(out_text)
        print("Execution done in: " + str(time.time() - init_time) + " s")

    if(cacheResults):
        translation_cache.set(key, out_text)
    return out_text


def onnx_execution_whisper_cache_reduced_ram(audio_data: NDArray[np.float64] | NDArray[np.float32], lang: str, sample_rate: int,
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
                                     log=True, profiling=False, cacheResults=False):
    init_time = time.time()

    initializer_time_count = 0
    encoder_time_count = 0
    decoder_time_count = 0
    cache_initializer_time_count = 0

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
    decoder_input_ids = torch.tensor([[WHISPER_START_TOKEN_ID, languageId, WHISPER_TRANSCRIBE_TOKEN_ID, WHISPER_NO_TIMESTAMPS_TOKEN_ID]], dtype=torch.int64).numpy()
    out = -1
    result = []

    output_names = []
    for i in range(12):
        output_names.append("present."+str(i)+".encoder.key")
        output_names.append("present."+str(i)+".encoder.value")

    # cache initializer execution
    initializer_time = time.time()
    initialDecoderOutput = cache_initializer_session.run(output_names, {"encoder_hidden_states": encoderOuput[0]})  #
    cache_initializer_time_count = time.time() - initializer_time
    #decoderOutput = initialDecoderOutput

    # first execution using only decoder with past
    output_names = ["logits"]
    for i in range(12):
        output_names.append("present."+str(i)+".decoder.key")
        output_names.append("present."+str(i)+".decoder.value")

    input_feed = {"input_ids": decoder_input_ids}
    count = 0
    for i in range(12):
        input_feed["past_key_values."+str(i)+".decoder.key"] = torch.zeros(1, 12, 0, 64, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".decoder.value"] = torch.zeros(1, 12, 0, 64, dtype=torch.float32).numpy()
        input_feed["past_key_values."+str(i)+".encoder.key"] = initialDecoderOutput[count]
        count = count+1
        input_feed["past_key_values."+str(i)+".encoder.value"] = initialDecoderOutput[count]
        count = count+1

    decoder_time = time.time()
    decoderOutput = decoder_session.run(output_names, input_feed)
    decoder_time_count = time.time() - decoder_time

    '''print("Initial input IDs:", decoder_input_ids)
    print("Initial logits shape:", decoderOutput[0].shape)
    print("Initial predicted tokens:", decoderOutput[0][0].argmax(axis=-1))
    print("Initial cache shape:", decoderOutput[1].shape)'''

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
        for i in range(12):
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

        '''logits = decoderOutput[0]
        print("Logits shape:", logits.shape)
        print("Predicted tokens:", logits[0].argmax(axis=-1))
        print("Selected token:", out)'''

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


def getWhisperLanguageId(lang: str):
    for index, content in enumerate(WHISPER_LANGUAGES):
        if(content == lang):
            return WHISPER_START_TOKEN_ID + index + 1
    return -1

def suppress_tokens(logits: np.ndarray, first_text_token: bool):
    logits[SUPPRESSED_TOKENS] = -np.inf

    if first_text_token:
        logits[BEGIN_SUPPRESSED_TOKENS] = -np.inf

class ModelType(enum.Enum):
    NLLB = 1
    MADLAD = 2
    GEMMA3 = 3
    TRANSLATEGEMMA = 4
    HYMT = 5
    HYMT_hf = 6

def compare_models_quality(
        initializer_path="onnx/Madlad/Optimum_Cache_Optimized/cache_initializer.onnx",
        encoder_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/encoder_model.onnx",
        decoder_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/decoder_model.onnx",
        embed_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/madlad_embed.onnx",
        initializer_quant_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/Quantized/HQQPerf/madlad_cache_initializer_4bit.onnx",
        encoder_quant_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/Quantized/HQQPerf/madlad_encoder_4bit.onnx",
        decoder_quant_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/Quantized/HQQPerf/madlad_decoder_4bit.onnx",
        embed_quant_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/Quantized/HQQPerf/madlad_embed_8bit.onnx",
        data_dir = "en-it", src_lan="eng_Latn", tgt_lan="it", modelType = ModelType.MADLAD, logFile = False, logFileFolder = "/Quality/HQQPerf/", logFileName = "madlad_quality_HQQPerf"
    ):
    
    dataset = datasets.load_dataset("Helsinki-NLP/opus-100", split="validation[150:250]", name=data_dir)

    providers = ['CPUExecutionProvider']

    if(modelType == ModelType.NLLB or modelType == ModelType.MADLAD):
        initializer_session = onnxruntime.InferenceSession(Path(initializer_path), providers=providers)
        encoder_session = onnxruntime.InferenceSession(Path(encoder_path), providers=providers)
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers)
        embed_session = onnxruntime.InferenceSession(Path(embed_path), providers=providers)

        initializer_session_quantized = onnxruntime.InferenceSession(Path(initializer_quant_path), providers=providers)
        encoder_session_quantized = onnxruntime.InferenceSession(Path(encoder_quant_path), providers=providers)
        decoder_session_quantized = onnxruntime.InferenceSession(Path(decoder_quant_path), providers=providers)
        embed_session_quantized = onnxruntime.InferenceSession(Path(embed_quant_path), providers=providers)
    elif(modelType != ModelType.HYMT_hf):
        decoder_session = onnxruntime.InferenceSession(Path(decoder_path), providers=providers)

        decoder_session_quantized = onnxruntime.InferenceSession(Path(decoder_quant_path), providers=providers)
    else:
        decoder_session = AutoModelForCausalLM.from_pretrained(decoder_path, use_cache=True, trust_remote_code=True, attn_implementation="eager")
        decoder_session.eval()

        if("FP8" not in decoder_quant_path):
            cfg=AutoConfig.from_pretrained(decoder_quant_path, trust_remote_code=True)
            quant_config = GPTQConfigDict.from_dict(cfg.quantization_config)
            quant_config.act_group_aware = False
            cfg.quantization_config = quant_config   # avoid conflict with desc_act=True
            cfg.use_cache = True
            decoder_session_quantized: HunYuanDenseV1ForCausalLM = HunYuanDenseV1ForCausalLM.from_pretrained(decoder_quant_path, config=cfg, trust_remote_code=True, dtype="auto", attn_implementation="eager")  #attn_implementation="eager"
            decoder_session_quantized.eval()
        else:
            decoder_session_quantized = AutoModelForCausalLM.from_pretrained(decoder_quant_path, use_cache=True, trust_remote_code=True, attn_implementation="eager")
            decoder_session_quantized.eval()

    src = data_dir.split('-')[0]

    levenshtein = NormalizedLevenshtein()
    sentencesEqual = 0
    sentencesDifferent = 0
    similarity_score_avg = 0
    for dataComplete in dataset:
        data = dataComplete['translation']
        if("íhVÿÿÿÿÿÿÿÿÿÿÿÿÿÿÿÿÿÿÿÿþÿÿÿReceive Time OutðËìv ÿÿÿÿÿÿÿÿÿÿÿÿ" in data[src]): continue  #used to skip a problematic input
        try:
            if(modelType == ModelType.NLLB):
                #esecuzione con encoder e decoder normali
                result = onnx_execution_nllb_cache_reduced_ram(data[src], src_lan, tgt_lan, encoder_session=encoder_session, decoder_session=decoder_session, initializer_session=initializer_session, embed_and_lm_head_session=embed_session, log=False)
                #esecuzione con encoder e decoder quantizzati
                result_quantized = onnx_execution_nllb_cache_reduced_ram(data[src], src_lan, tgt_lan, encoder_session=encoder_session_quantized, decoder_session=decoder_session_quantized, initializer_session=initializer_session_quantized, embed_and_lm_head_session=embed_session_quantized, log=False)
            elif(modelType == ModelType.MADLAD):
                #esecuzione con encoder e decoder normali
                result = onnx_execution_madlad_cache_reduced_ram(data[src], tgt_lan, encoder_session=encoder_session, decoder_session=decoder_session, initializer_session=initializer_session, embed_session=embed_session, log=False, cacheResults=True)
                #esecuzione con encoder e decoder quantizzati
                result_quantized = onnx_execution_madlad_cache_reduced_ram(data[src], tgt_lan, encoder_session=encoder_session_quantized, decoder_session=decoder_session_quantized, initializer_session=initializer_session_quantized, embed_session=embed_session_quantized, log=False, cacheResults=False)
            elif(modelType == ModelType.GEMMA3):
                #esecuzione con decoder normale
                result = onnx_execution_gemma3_cache(data[src], src_lan, tgt_lan, decoder_session=decoder_session, log=False, cacheResults=True)
                #esecuzione con decoder quantizzato
                result_quantized = onnx_execution_gemma3_cache(data[src], src_lan, tgt_lan, decoder_session=decoder_session_quantized, log=False, cacheResults=False)
            elif(modelType == ModelType.TRANSLATEGEMMA):
                #esecuzione con decoder normale
                result = onnx_execution_translate_gemma_cache(data[src], src_lan, tgt_lan, decoder_session=decoder_session, log=False, cacheResults=True)
                #esecuzione con decoder quantizzato
                result_quantized = onnx_execution_translate_gemma_cache(data[src], src_lan, tgt_lan, decoder_session=decoder_session_quantized, log=False, cacheResults=False)
            elif(modelType == ModelType.HYMT):
                #esecuzione con decoder normale
                result = onnx_execution_hy_cache(data[src], src_lan, tgt_lan, decoder_session=decoder_session, log=False, cacheResults=True)
                #esecuzione con decoder quantizzato
                result_quantized = onnx_execution_hy_cache(data[src], src_lan, tgt_lan, decoder_session=decoder_session_quantized, log=False, cacheResults=False)
            elif(modelType == ModelType.HYMT_hf):
                #esecuzione con decoder normale
                result = execute_decoder_only_hf(data[src], src_lan, tgt_lan, model_name=decoder_path, decoder_session=decoder_session, log=False, cacheResults=True)
                #esecuzione con decoder quantizzato
                result_quantized = execute_decoder_only_hf(data[src], src_lan, tgt_lan, model_name=decoder_quant_path, decoder_session=decoder_session_quantized, quantized=(False if "FP8" in decoder_quant_path else True), log=False, cacheResults=False)

            similarity_score = 1
            if(result != result_quantized):
                print('')
                print("The sentence |"+data[src]+"| is different")
                print("Normal: "+result)
                print("Quantized: "+result_quantized)
                sentencesDifferent = sentencesDifferent+1
                similarity_score = levenshtein.similarity(result, result_quantized)
                print("Similarity Score: "+str(similarity_score))
                if(logFile):
                    with open(logFileFolder + logFileName + "_" + data_dir + ".txt", 'a+') as f:
                        f.write("\n")
                        f.write("The sentence |"+data[src]+"| is different\n")
                        f.write("Normal: "+result+"\n")
                        f.write("Quantized: "+result_quantized+"\n")
                        f.write("Similarity Score: "+str(similarity_score)+"\n")
            else:
                #print("The sentence |"+result+"| is equal")
                sentencesEqual = sentencesEqual+1

            similarity_score_avg = similarity_score_avg + similarity_score
        except:
            print("Error translating: "+data[src])

    similarity_score_avg = similarity_score_avg/len(dataset)

    print('')
    print('')
    print("Sentences equals: "+str(sentencesEqual))
    print("Sentences different: "+str(sentencesDifferent))
    print("Similarity score avg: "+str(similarity_score_avg))
    
    if(logFile):
        with open(logFileFolder + logFileName + "_" + data_dir + ".txt", 'a+') as f:
            f.write("\n\n")
            f.write("Sentences equals: "+str(sentencesEqual)+"\n")
            f.write("Sentences different: "+str(sentencesDifferent)+"\n")
            f.write("Similarity score avg: "+str(similarity_score_avg)+"\n")
    
    return similarity_score_avg


def compare_models_quality_multi_language(
        initializer_path="onnx/Madlad/Optimum_Cache_Optimized/cache_initializer.onnx",
        encoder_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/encoder_model.onnx",
        decoder_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/decoder_model.onnx",
        embed_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/madlad_embed.onnx",
        initializer_quant_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/Quantized/HQQPerf/madlad_cache_initializer_4bit.onnx",
        encoder_quant_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/Quantized/HQQPerf/madlad_encoder_4bit.onnx",
        decoder_quant_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/Quantized/HQQPerf/madlad_decoder_4bit.onnx",
        embed_quant_path="onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/Quantized/HQQPerf/madlad_embed_8bit.onnx",
        modelType = ModelType.MADLAD, logFile = True, logFileFolder = "onnx/Madlad/Optimum_Cache_Optimized/ReducedRam/Quantized/Quality/HQQPerf/", logFileName = "madlad_quality_HQQPerf"
    ):
    
    if(logFile):
        os.makedirs(logFileFolder, exist_ok=True)

    src_languages = []
    tgt_languages = []
    if(modelType == ModelType.NLLB):
        src_languages = ["eng_Latn", "eng_Latn", "eng_Latn", "eng_Latn", "eng_Latn", "deu_Latn"]
        tgt_languages = ["ita_Latn", "zho_Hans", "jpn_Jpan", "spa_Latn", "fra_Latn", "eng_Latn"]
    elif(modelType == ModelType.MADLAD or modelType == ModelType.TRANSLATEGEMMA ):
        src_languages = ["en", "en", "en", "en", "en", "de"]
        tgt_languages = ["it", "zh", "ja", "es", "fr", "en"]  #for previous tests Madlad had used jp instead of ja, I need to test it again with ja
    elif(modelType == ModelType.GEMMA3):
        src_languages = ["English", "English", "English", "English", "English", "German"]
        tgt_languages = ["Italian", "Chinese", "Japanese", "Spanish", "French", "English"]
    elif(modelType == ModelType.HYMT or modelType == ModelType.HYMT_hf):
        src_languages = ["English", "English", "English", "English", "English", "German"]
        tgt_languages = ["Italian", "Chinese", "Japanese", "Spanish", "French", "English"]

    similarity_score_en_it = compare_models_quality(initializer_path, encoder_path, decoder_path, embed_path, initializer_quant_path,
                                                    encoder_quant_path, decoder_quant_path, embed_quant_path,
                                                    data_dir="en-it", src_lan=src_languages[0], tgt_lan=tgt_languages[0], modelType=modelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName)  #english to italian
    similarity_score_en_zh = compare_models_quality(initializer_path, encoder_path, decoder_path, embed_path, initializer_quant_path,
                                                    encoder_quant_path, decoder_quant_path, embed_quant_path,
                                                    data_dir="en-zh", src_lan=src_languages[1], tgt_lan=tgt_languages[1], modelType=modelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName)  #english to chinese (simplified)
    similarity_score_en_ja = compare_models_quality(initializer_path, encoder_path, decoder_path, embed_path, initializer_quant_path,
                                                    encoder_quant_path, decoder_quant_path, embed_quant_path,
                                                    data_dir="en-ja", src_lan=src_languages[2], tgt_lan=tgt_languages[2], modelType=modelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName)  #english to japanese
    similarity_score_en_es = compare_models_quality(initializer_path, encoder_path, decoder_path, embed_path, initializer_quant_path,
                                                    encoder_quant_path, decoder_quant_path, embed_quant_path,
                                                    data_dir="en-es", src_lan=src_languages[3], tgt_lan=tgt_languages[3], modelType=modelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName)  #english to spanish
    similarity_score_en_fr = compare_models_quality(initializer_path, encoder_path, decoder_path, embed_path, initializer_quant_path,
                                                    encoder_quant_path, decoder_quant_path, embed_quant_path,
                                                    data_dir="en-fr", src_lan=src_languages[4], tgt_lan=tgt_languages[4], modelType=modelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName)  #english to french
    similarity_score_de_en = compare_models_quality(initializer_path, encoder_path, decoder_path, embed_path, initializer_quant_path,
                                                    encoder_quant_path, decoder_quant_path, embed_quant_path,
                                                    data_dir="de-en", src_lan=src_languages[5], tgt_lan=tgt_languages[5], modelType=modelType,
                                                    logFile=logFile, logFileFolder=logFileFolder, logFileName=logFileName)  #german to english
        

    similarity_score_avg = (similarity_score_en_it + similarity_score_en_zh + similarity_score_en_ja + similarity_score_en_es + similarity_score_en_fr + similarity_score_de_en)/6

    print("TOTAL Similarity score avg: "+str(similarity_score_avg))
    if(logFile):
        with open(logFileFolder + logFileName + ".txt", 'a+') as f:
            f.write("TOTAL Similarity score avg: "+str(similarity_score_avg)+"\n")



