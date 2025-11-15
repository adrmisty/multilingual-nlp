@echo off
setlocal enabledelayedexpansion

:: Paths to UDPipe (model) + conllu data
set UDPIPE=.\udpipe.exe
set OUTPUT_MODEL=.\bxr_bdt.udpipe
set TRAIN_DATA=.\bxr_bdt-ud-train.conllu
set TEST_DATA=.\bxr_bdt-ud-test.conllu
set TEMP_OUTPUT=.\evaluation_results.txt

:: Train the tokenizer
echo Training UDPipe tokenizer for Buryat (bxr_bdt)...
%UDPIPE% --train --tagger=none --parser=none --tokenizer='split_on_newline=1,split_on_punctuation=1,detokenize=0' %OUTPUT_MODEL% < %TRAIN_DATA%
echo Training complete!

:: Evaluate the tokenizer
echo Evaluating the tokenizer...
%UDPIPE% --accuracy --tokenizer=presegmented %OUTPUT_MODEL% < %TEST_DATA% > %TEMP_OUTPUT%
type %TEMP_OUTPUT%
echo Evaluation complete!

:: Test tokenization on raw text
echo Testing tokenization on sample raw text (2 sentences!)...
echo Гэр хадын саана байна. Тэрэ хүн архи тамхияа хаяжа үзэбэ. | %UDPIPE% --tokenize --output=conllu %OUTPUT_MODEL%
echo Tokenization test for Buryat complete! :-)
