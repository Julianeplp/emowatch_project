# This code was used to calculate the f1 scores.

lines = []
with open("output", "r") as file:
    for line in file: 
        lines.append(line.split())

emotions = ["happy", "neutral", "sad", "anger", "fear", "surprise", "disgust"]

f1_scores = []

for emotion in emotions:
    tp = 0
    fp = 0
    fn = 0
    for line in lines: 
        real_emotion = line[1]
        predicted_emotion = line[0]

        if emotion == real_emotion and emotion == predicted_emotion:
            tp += 1
        elif predicted_emotion == emotion and emotion != real_emotion:
            fp += 1
        elif predicted_emotion != emotion and emotion == real_emotion:
            fn += 1
        else:
            pass
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)

    f1_score = 2* (precision * recall)/(precision + recall)
    f1_scores.append(f1_score)
    print(f"F1 score for {emotion}: {f1_score}")  
    print(f"btw, there were {tp} true positives, {fp} false positives, {fn} false negatives")
    
sum = 0
for e in f1_scores: 
    sum = sum + e
print(f"average F1 score: {sum/7}")

    
 
