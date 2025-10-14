# EURECOM-1A-S1 - AUDIO FRONTEND

## Structure of the files : 
* extract.py -> contains the function that extracts features from an audio file for the AI
* main.py -> for now, functions "en vrac", can record a 5 sec audio, noise reduce it, and extract its features. We can use this later when the AI will be trained, we'll directly output the features to the AI. By uncommenting the call to the function main, you can also see the results of VAD. 
* requirements.txt -> contains all the dependences. You can install them by just doing:
  > pip install -r requirements.txt
