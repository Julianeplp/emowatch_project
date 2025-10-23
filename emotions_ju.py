import json
import os
import pygame
import time

# dossier où se trouvent les images
image_dir = "/Users/juliane/Desktop/Project S5/emotions/"

# fichiers JSON générés par l'IA
video_file = "predictions_video.json"
audio_file = "predictions_audio.json"

# associer émotions aux images
images = {
    "joie": "joie.png",
    "peur": "peur.png",
    "degout": "degout.png",
    "neutre": "neutre.png",
    "surpris": "surpris.png",
    "triste": "triste.png",
    "colere": "colere.png"
}

default_emotion = "neutre"  # affichée si aucun fichier dispo

def charger_predictions(fichier):
    if os.path.exists(fichier):
        try:
            with open(fichier, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"⚠️ Error in {fichier}")
    return None

def emotion_dominante(predictions):
    if predictions:
        return max(predictions, key=predictions.get)
    return None

# initialisation pygame
pygame.init()
screen = pygame.display.set_mode((0,0), pygame.FULLSCREEN)
pygame.display.set_caption("Emotions display")

running = True
refresh_interval = 1  # secondes --> 0.1s

while running:
    # charger les prédictions vidéo et audio
    pred_video = charger_predictions(video_file)
    pred_audio = charger_predictions(audio_file)

    emo_video = emotion_dominante(pred_video)
    emo_audio = emotion_dominante(pred_audio)

    # décision finale
    if emo_video and emo_audio:
        if emo_video == emo_audio:
            dominant_emotion = emo_video
        else:
            dominant_emotion = emo_video  # priorité à la vidéo
    elif emo_video:
        dominant_emotion = emo_video
    elif emo_audio:
        dominant_emotion = emo_audio
    else:
        dominant_emotion = default_emotion

    # vérification + affichage
    if dominant_emotion in images:
        image_path = os.path.join(image_dir, images[dominant_emotion])

        if os.path.exists(image_path):
            img = pygame.image.load(image_path)
            img = pygame.transform.scale(img, screen.get_size())
            screen.blit(img, (0,0))
            pygame.display.flip()
        else:
            print(f"⚠️ Image not found for {dominant_emotion}")
    else:
        print(f"⚠️ Emotion unknown : {dominant_emotion}")

    # attente + gestion des événements
    start_time = time.time()
    while time.time() - start_time < refresh_interval:
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN or event.type == pygame.QUIT:
                running = False
        pygame.time.delay(10) # pause 0.01s --> limiter l'usage CPU

pygame.quit()