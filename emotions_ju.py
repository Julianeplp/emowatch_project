import json
import os
import pygame

video_file = "predictions_video.json"
audio_file = "predictions_audio.json"
average_file = "predictions_averages.json"

image_dir = "/Users/juliane/Desktop/Project S5/emotions/"
images = {
    "joy": "joy.png",
    "fear": "fear.png",
    "sadness": "sadness.png",
    "anger": "anger.png",
    "surprise": "surprise.png",
    "disgust": "disgust.png",
    "neutral": "neutral.png",
}

def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {str(k).strip().lower(): float(v) for k, v in data.items() if isinstance(v, (int, float))}
    except Exception as e:
        print(f"[json] {path}: {e}")
        return {}

def average(d1, d2):
    out = {}
    for k in set(d1) | set(d2):
        vals = [d1.get(k), d2.get(k)]
        vals = [v for v in vals if v is not None]
        if vals:
            out[k] = sum(vals) / len(vals)
    return out

def dominant(d):
    return max(d, key=d.get) if d else "neutral"

def load_image(emotion):
    filename = images.get(emotion, "")
    path = os.path.join(image_dir, filename)
    print(f"[image] {emotion} -> {path}")
    if os.path.exists(path):
        try:
            img = pygame.image.load(path).convert_alpha()
            img = pygame.transform.smoothscale(img, (600, 450))
            return img
        except Exception as e:
            print("[image] load fail:", e)
    else:
        print("[image] not found")
    return None

def main():
    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("dominant emotion")
    clock = pygame.time.Clock()

    current_emotion = None
    current_image = None
    last_averages = None

    running = True
    while running:
        video = load_json(video_file)
        audio = load_json(audio_file)
        averages = average(video, audio)

        if averages != last_averages:
            try:
                with open(average_file, "w", encoding="utf-8") as f:
                    json.dump(averages, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print("[avg] write fail :", e)
            last_averages = averages

        emotion = dominant(averages)

        if emotion != current_emotion:
            current_emotion = emotion
            current_image = load_image(current_emotion)
            print("dominant :", current_emotion)

        screen.fill((255, 255, 255))

        if current_image:
            rect = current_image.get_rect(center=(400, 300))
            screen.blit(current_image, rect)
        else:
            try:
                font = pygame.font.SysFont(None, 48)
                txt = font.render(current_emotion or "neutral", True, (0, 0, 0))
                screen.blit(txt, txt.get_rect(center=(400, 300)))
            except Exception as e:
                print("[font] fail:", e)

        pygame.display.flip()

        for e in pygame.event.get():
            if e.type in (pygame.QUIT, pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                running = False

        clock.tick(10)

    pygame.quit()

if __name__ == "__main__":
    main()
