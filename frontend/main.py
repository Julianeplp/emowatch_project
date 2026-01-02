import pyaudio
import wave
import matplotlib.pyplot as plt
import webrtcvad
from scipy.io import wavfile
import noisereduce as nr
from extract import extract_all

"""
Last modification : Zide, 14/10, 11AM.
Functions "en vrac"

Currently, the main program can :
- record audio for 5 seconds
- noisereduce the audio 
- extract features from audio and print them
"""
################################################################################################

#to remove from the code


#Getting n seconds of microphone input into audio frames + conversion in a .wav file
#source : tutorial from AssemblyAI (Youtube)

def get_input(n : int):
    CHUNK = 1024   
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 44100   #sampling rate (fréquence d'échantillonage)

    p = pyaudio.PyAudio()

    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)

    print("Recording...")

    frames = []
    seconds = n

    for loop in range (int(RATE/CHUNK*seconds)):
        data = stream.read(CHUNK)
        frames.append(data)
        
    print("Recording stopped")

    stream.stop_stream()
    stream.close()
    p.terminate()

    #print(len(frames))
    wf = wave.open("test_rec.wav",'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()


#####################################################################################################

# To remove from the code

# VAD (Voice Activity Detection)
# Source : StackOverflow
# It works pretty well detecting speech, but speech only. We'll need to do noise reduction first.


# Runs the VAD on 10 ms of silence. The result should be False.
def test_vad_silence():
    vad = webrtcvad.Vad(2)

    sample_rate = 16000
    frame_duration = 10  # ms
    frame = b'\x00\x00' * int(sample_rate * frame_duration / 1000)
    print('Contains speech: %s' % (vad.is_speech(frame, sample_rate)))

####################################################################################################

#Adding noise reduction

#source : noisereduce documentation

def noisereduce(filename):
    rate, data = wavfile.read(filename)
    reduced_noise = nr.reduce_noise(y=data, sr=rate)
    wavfile.write("nr_"+filename, rate, reduced_noise)

####################################################################################################
                        ##############################################
                        #                MAIN PROGRAM                #
                        ##############################################

def main():
    #### TEST VAD (without noise reduction) for 10 seconds + display of the activity using plt:
    #(spoiler : it works pretty well)
    
                
    CHUNK = 480  
    FORMAT = pyaudio.paInt16
    CHANNELS = 1 #(1 single channel is a must)
    RATE = 16000 #typically, VADs seem to prefer 16kHz 
                            
    p = pyaudio.PyAudio()


    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)

    print("Recording...")

    #initializations
    vad = webrtcvad.Vad(2)
    frames = []
    seconds = 10
    vad_tab = [] #array containing true/false for every chunk where voice was detected or not

    #Getting audio
    for i in range (int(RATE/CHUNK*seconds)):
        data = stream.read(CHUNK)
        frames.append(data)
        vad_tab.append(vad.is_speech(data, RATE))
        
        
    print("Recording stopped")

    #print("vad_tab :")
    #print(vad_tab)

    #Stop the reccording
    stream.stop_stream()
    stream.close()
    p.terminate()

    #Saving audio frames to a single .wav file
    wf = wave.open("test_rec.wav",'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()

    #noise reduction
    noisereduce("test_rec.wav")


    #Display of voice activity per chunk
    plt.plot(vad_tab)
    plt.ylabel("detection of voice (true/false)")
    plt.xlabel("number of chunks (normally a chunk should be around 10-30ms time)")
    plt.show()


#main()

get_input(5)
noisereduce("test_rec.wav")
audio_features = extract_all("nr_test_rec.wav") # To give to the AI
print(audio_features)
