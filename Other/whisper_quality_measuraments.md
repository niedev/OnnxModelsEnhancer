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



#### Performance:

Non so perché ma la frase demo nell'app demo impiega 6.3s invece di 1.6s della versione small (anche se secondo la repo di whisper il modello turbo dovrebbe essere più veloce),
il consumo di RAM è di circa 1GB, ma incrementa di molto a ogni esecuzione, quindi controllare prima il codice dell'inferenza nell'app demo e cercare errori.
Testare anche le performance dei modelli WO8bit e WO4bit, per vedere se il problema sta li.