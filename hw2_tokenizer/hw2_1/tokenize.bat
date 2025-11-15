@echo off
setlocal enabledelayedexpansion

:: Paths to UDPipe, models, and data
set UDPIPE=.\udpipe-1.3\udpipe.exe
set UD_PATH=.\ud-2.5
set DATA_PATH=.\data
set RESULTS_PATH=.\results
set CONLLU_PATH=.\data\conllu

if not exist %RESULTS_PATH% mkdir %RESULTS_PATH%

:: Tokenize!!
echo [
echo 1. Tokenizing Cantonese (with a Mandarin tokenizer)...
%UDPIPE% --tokenize %UD_PATH%\mandarin.udpipe < %DATA_PATH%\cantonese.txt > %RESULTS_PATH%\cantonese-tokenized.txt

echo 2. Tokenizing Buryat (with a Russian tokenizer)...
%UDPIPE% --tokenize %UD_PATH%\old_russian.udpipe < %DATA_PATH%\buryat.txt > %RESULTS_PATH%\buryat-tokenized.txt

echo 3.1 Tokenizing Sorbian (with a Czech tokenizer)...
%UDPIPE% --tokenize %UD_PATH%\czech.udpipe < %DATA_PATH%\sorbian.txt > %RESULTS_PATH%\sorbian_cs-tokenized.txt

echo 3.2 Tokenizing Sorbian (with a Polish tokenizer)...
%UDPIPE% --tokenize %UD_PATH%\polish.udpipe < %DATA_PATH%\sorbian.txt > %RESULTS_PATH%\sorbian-tokenized.txt

:: Evaluate!!
echo [
echo Running evaluation (Python)...
python tokenizer_eval.py

echo Tokenization evaluation complete :-D
