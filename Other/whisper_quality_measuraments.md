# Whisper Small


I tested the detokenizer separately, and it is identical to the one from Hugging Face, which is officially used by Whisper-small. 

 

## Non quantized model: 

Score difference between the transcription from the unquantized ONNX model and the actual transcription from the dataset.


### Non quantized hf beam size 5:

Italian: 
Similarity absolute: 0.97,   WER: 12     


Chinese (simplified):  
Similarity absolute: 0.70,   WER: 30
 

Japan:  
Similarity absolute: 0.88,   WER: 13 
 

Spanish:  
Similarity absolute: 0.95,   WER: 11   (1 error, probably the audio was too long) 
 

French:  
Similarity absolute: 0.94,   WER: 16


English:  
Similarity absolute: 0.95,   WER: 13 
 

Average:  
Similarity absolute: 0.90,   WER: 15.6



### Non quantized hf:

Italian: 
Similarity absolute: 0.96,   WER: 14     


Chinese (simplified):  
Similarity absolute: 0.69,   WER: 31 
 

Japan:  
Similarity absolute: 0.86,   WER: 14     
 

Spanish:  
Similarity absolute: 0.95,   WER: 11   (1 error, probably the audio was too long) 
 

French:  
Similarity absolute: 0.93,   WER: 17 
 

English:  
Similarity absolute: 0.95,   WER: 13 
 

Average:  
Similarity absolute: 0.89,   WER: 16.5 



### Non quantized onnx:

Italian: 
Similarity absolute: 0.96,   WER: 14     


Chinese (simplified):  
Similarity absolute: 0.69,   WER: 31 
 

Japan:  
Similarity absolute: 0.86,   WER: 14     
 

Spanish:  
Similarity absolute: 0.95,   WER: 11   (1 error, probably the audio was too long) 
 

French:  
Similarity absolute: 0.93,   WER: 17 
 

English:  
Similarity absolute: 0.95,   WER: 13 
 

Average:  
Similarity absolute: 0.89,   WER: 16.6 

 

# Whisper Small quantized

Relative quality represents the similarity compared to the non quantized onnx model results, same thing for the equals numer.

All these models have the following default settings (they differ only if specified, for example the original 8bit): 

    Block size: 128 

    Weight only quantization (with casting based on accuracy level) 

    Symmetric: false 

    Operatori quantizzati: MatMul 

    Axis: 1 

    QOperator (invece di QDQ)



## 4bit 


### RTN 4bit: 

Italian:  
Relative: 0.98,  Absolute: 0.95 (vs 0.96),  WER: 16 (vs 14)    (24/100 equals) 
 

Chinese (simplified):  
Relative: 0.90,  Absolute: 0.67 (vs 0.69),  WER: 33 (vs 31)    (21/100 equals) 
 

Japan:  
Relative: 0.92, Absolute: 0.85 (vs 0.86),  WER: 15 (vs 14)      (13/100 equals) 
 

Spanish: 
Relative: 0.97, Absolute: 0.95 (vs 0.95),  WER: 12 (vs 11)      (38/100 equals, 1 error) 
 

French: 
Relative: 0.96, Absolute: 0.92 (vs 0.93),  WER: 19 (vs 17)      (31/100 equals) 
 

English: 
Relative: 0.98, Absolute: 0.95 (vs 0.95),  WER: 14 (vs 13)      (49/100 equals) 
 

Average: 
Relative: 0.95, Absolute: 0.88 (vs 0.89),  WER: 18.1 (vs 16.6)      (29/100 equals) 

 


## 8bit 


### RTN 8bit:

Italian:  
Relative: 0.99,  Absolute: 0.96 (vs 0.96),  WER: 14 (vs 14)    (63/100 equals) 
 

Chinese (simplified):  
Relative: 0.95,  Absolute: 0.69 (vs 0.69),  WER: 31 (vs 31)    (47/100 equals) 
 

Japan:  
Relative: 0.96, Absolute: 0.86 (vs 0.86),  WER: 14 (vs 14)      (41/100 equals) 
 

Spanish: 
Relative: 0.98, Absolute: 0.95 (vs 0.95),  WER: 11 (vs 11)      (67/100 equals, 1 error) 
 

French: 
Relative: 0.98, Absolute: 0.93 (vs 0.93),  WER: 17 (vs 17)      (55/100 equals) 
 

English: 
Relative: 0.99, Absolute: 0.95 (vs 0.95),  WER: 14 (vs 13)      (74/100 equals) 
 

Average: 
Relative: 0.97, Absolute: 0.89 (vs 0.89),  WER: 16.8 (vs 16.6)      (58/100 equals)



### Original 8bit:

Italian:  
Relative: 0.98,  Absolute: 0.96 (vs 0.96),  WER: 13 (vs 14)    (37/100 equals) 
 

Chinese (simplified):  
Relative: 0.89,  Absolute: 0.66 (vs 0.69),  WER: 33 (vs 31)    (13/100 equals) 
 

Japan:  
Relative: 0.89, Absolute: 0.83 (vs 0.86),  WER: 18 (vs 14)      (12/100 equals) 
 

Spanish: 
Relative: 0.97, Absolute: 0.94 (vs 0.95),  WER: 14 (vs 11)      (35/100 equals, 1 error) 
 

French: 
Relative: 0.96, Absolute: 0.92 (vs 0.93),  WER: 20 (vs 17)      (31/100 equals) 
 

English: 
Relative: 0.99, Absolute: 0.94 (vs 0.95),  WER: 14 (vs 13)      (50/100 equals) 
 

Average: 
Relative: 0.95, Absolute: 0.88 (vs 0.89),  WER: 18.8 (vs 16.6)      (30/100 equals)




# Whisper Turbo


## non quantized hf:

Italian: 
Similarity absolute: 0.98,   WER: 7


Chinese (simplified):  
Similarity absolute: 0.85,   WER: 15
 

Japan:  
Similarity absolute: 0.94,   WER: 6     
 

Spanish:  
Similarity absolute: 0.96,   WER: 8   (1 error, probably the audio was too long) 
 

French:  
Similarity absolute: 0.96,   WER: 11
 

English:  
Similarity absolute: 0.96,   WER: 10 
 

Average:  
Similarity absolute: 0.94,   WER: 9.5


## non quantized hf:

Italian: 
Similarity absolute: 0.98,   WER: 7


Chinese (simplified):  
Similarity absolute: 0.85,   WER: 15
 

Japan:  
Similarity absolute: 0.94,   WER: 6     
 

Spanish:  
Similarity absolute: 0.97,   WER: 8   (1 error, probably the audio was too long) 
 

French:  
Similarity absolute: 0.96,   WER: 11
 

English:  
Similarity absolute: 0.96,   WER: 10 
 

Average:  
Similarity absolute: 0.94,   WER: 9.5



## RTN 4bit:

Italian:  
Relative: 0.996,  Absolute: 0.98 (vs 0.98),  WER: 7 (vs 7)    (67/100 equals) 
 

Chinese (simplified):  
Relative: 0.97,  Absolute: 0.84 (vs 0.85),  WER: 16 (vs 15)    (40/100 equals)


Japan:  
Relative: 0.97, Absolute: 0.93 (vs 0.94),  WER: 7 (vs 6)      (48/100 equals) 
 

Spanish: 
Relative: 0.996, Absolute: 0.97 (vs 0.97),  WER: 9 (vs 8)      (75/100 equals, 1 error) 
 

French: 
Relative: 0.99, Absolute: 0.96 (vs 0.96),  WER: 11 (vs 11)      (59/100 equals) 
 

English: 
Relative: 0.99, Absolute: 0.95 (vs 0.96),  WER: 11 (vs 10)      (80/100 equals) 
 

Average: 
Relative: 0.99, Absolute: 0.94 (vs 0.94),  WER: 10.1 (vs 9.5)      (62/100 equals)




# Whisper Medium


## non quantized onnx:

Italian: 
Similarity absolute: 0.97,   WER: 10


Chinese (simplified):  
Similarity absolute: 0.81,   WER: 19
 

Japan:  
Similarity absolute: 0.91,   WER: 9     
 

Spanish:  
Similarity absolute: 0.97,   WER: 10 
 

French:  
Similarity absolute: 0.95,   WER: 13
 

English:  
Similarity absolute: 0.96,   WER: 10 
 

Average:  
Similarity absolute: 0.93,   WER: 11.8



## RTN 4bit:

Italian:  
Relative: 0.99,  Absolute: 0.96 (vs 0.97),  WER: 10 (vs 10)    (48/100 equals) 
 

Chinese (simplified):  
Relative: 0.91,  Absolute: 0.80 (vs 0.81),  WER: 20 (vs 19)    (25/100 equals)


Japan:  
Relative: 0.95, Absolute: 0.91 (vs 0.91),  WER: 9 (vs 9)      (26/100 equals) 
 

Spanish: 
Relative: 0.99, Absolute: 0.97 (vs 0.97),  WER: 10 (vs 10)      (43/100 equals) 
 

French: 
Relative: 0.98, Absolute: 0.95 (vs 0.95),  WER: 14 (vs 13)      (46/100 equals) 
 

English: 
Relative: 0.99, Absolute: 0.95 (vs 0.96),  WER: 11 (vs 10)      (66/100 equals) 
 

Average: 
Relative: 0.97, Absolute: 0.92 (vs 0.93),  WER: 12.4 (vs 11.8)      (42/100 equals)




# Performance:

Non so perché ma la frase demo nell'app demo impiega 6.3s per Turbo e 4s per Medium invece di 1.6s della versione small (anche se secondo la repo di whisper il modello turbo dovrebbe essere più veloce),
il consumo di RAM è di circa 1GB, ma incrementa di molto a ogni esecuzione, quindi controllare prima il codice dell'inferenza nell'app demo e cercare errori.
Testare anche le performance dei modelli WO8bit e WO4bit, per vedere se il problema sta li.

Small Original: 1.25s, 820MB RAM,   wer: 18.8
Small WOInt4:   1.33s, 715MB RAM,  wer: 18.1
Small WOInt8:   1.25s, 800MB RAM,   wer: 16.8
Medium WOInt4:  4s, 1.2GB RAM,     wer: 12.4
Turbo WOInt4:   6.7s, 1.3GB RAM,   wer: 10.1

In Small WOInt8, impieghiamo 1.04s per l'esecuzione dell'encoder, e 0.5s per il decoder (10ms per parola)
In Medium WOInt8, impieghiamo 3.14s per l'esecuzione dell'encoder, e 0.76s per il decoder (19ms per parola)
In Whisper Turbo, impieghiamo 6.48s per l'esecuzione dell'encoder, e 0.22s per il decoder (4ms per parola)

Per quanto riguarda la qualità, la frase demo di Wesa sbaglia ancora dating in small WOInt8 (anche se con migliore qualità), invece con turbo WOInt4 la trascrizione è perfetta.

Probabilmente questa differenza di prestazioni è dovuta al fatto che i miglioramenti di performance di whisper turbo avvengono solo per le GPU, non per le CPU, a causa dell'encoder più grande.
Testare le performance di modelli turbo q4 con Vulkan e Whisper.cpp

Testare anche il modello whisper medium int4

Come in turbo, la frase demo di Wesa, anche con Whisper Medium WO4bit, è perfetta.
Il problema sono ancora le performance, infatti impiega dai 4s ai 6s per la frase demo.

Come sospettavo, il problema delle performance deludenti dei modelli più grandi è che l'encoder è troppo grande, e la dimensione e il costo di alcune MatMul (tra 2 activation, quindi senza pesi fissi) (nelle attention) che esegue, aumenta esponenzialmente all'aumentare dei parametri.
Quindi l'unica soluzione al momento è quella di usare OnnxRuntime con WebGpu EP nativo solo per l'encoder, e vedere se in questo modo le prestazioni migliorano, altrimenti ci penserò in futuro a una ottimizzazione seria (ma che richiede tempo) e per adesso userò il modello small WOINT8, che comunque migliora il wer di 2 punti (10% circa) senza nessun problema di prestazioni.
WebGpu nativo è integrato e supportato senza problemi con l'ultima versione di onnxruntime, tuttavia, quando eseguiamo l'encoder con WOInt4 e accuracy_level 4 crasha (sia Medium che Turbo che Small, anche ottimizzati per la GPU con block_size di 32 e con sizes fisse), mentre con accuracy_level 0, 1 o 2 le performance sono scadenti (30s), questo non è dovuto a un errore di integrazione ma a un bug (https://dawn.googlesource.com/dawn.git/+/4b9a15b31dc8e1d615af8538888cbbb11289d671) di Google Dawn, usato come ponte tra onnxruntime webgpu e vulkan.
Quindi implementerò Whisper Medium o Turbo in futuro, quando OnnxRuntime WebGpu sarà più stabile, oppure quando avrò tempo di valutare anche l'uso di WHisper.cpp con supporto alla GPU.
Per adesso integrerò solo whisper small WOInt4 (RTN).