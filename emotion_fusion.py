import numpy as np
import logging
from config_loader import config

logger = logging.getLogger(__name__)
logger_level = config.logger.fusion
logger.setLevel(logger_level)

class EmotionFusion:
    """
    Classe responsable de la fusion des probabilités d'émotion provenant
    de l'audio et de la vidéo.
    """
    # Liste des émotions ordonnées
    UNIFIED_EMOTIONS = ['neutral', 'happy', 'sad', 'angry', 'surprised', 'fearful', 'disgust']
    
    # Ordre des labels audio pour le mapping par index
    AUDIO_LABELS_ORDER = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    
    # Ordre des labels vidéo pour le mapping par index
    VIDEO_LABELS_ORDER = ['surprised', 'fearful', 'disgust', 'happy', 'sad', 'angry', 'neutral']

    def __init__(self):
        self.audio_weight = config.fusion.audio_weight
        self.video_weight = config.fusion.video_weight
        
        # Normalisation des poids pour s'assurer que la somme fait 1 (si non nul)
        total_weight = self.audio_weight + self.video_weight
        if total_weight > 0:
            self.audio_weight /= total_weight
            self.video_weight /= total_weight
        else:
            logger.warning("Poids audio et vidéo nuls. Utilisation de 0.5/0.5 par défaut.")
            self.audio_weight = 0.5
            self.video_weight = 0.5
            
        print(f"DEBUG: EmotionFusion Logger Level: {logger.level} (Effective: {logger.getEffectiveLevel()})")
        logger.info(f"EmotionFusion initialisé avec Audio={self.audio_weight:.2f}, Video={self.video_weight:.2f}")

    def fuse(self, audio_probs: np.ndarray, video_probs: np.ndarray, ignore_audio: bool = False) -> dict:
        """
        Fusionne les vecteurs de probabilités audio et vidéo.
        
        Args:
            audio_probs: Array numpy des probas audio (ordre AUDIO_LABELS_ORDER)
            video_probs: Array numpy des probas vidéo (ordre VIDEO_LABELS_ORDER)
            ignore_audio: Si True, force le poids de l'audio à 0.
            
        Returns:
            Dictionnaire contenant:
            - 'fused_probs': Array des probabilités fusionnées (ordre UNIFIED_EMOTIONS)
            - 'dominant_id': Index de l'émotion dominante
            - 'dominant_emotion': Label de l'émotion dominante
            - 'confidence': Score de l'émotion dominante
        """
        
        # Gestion des cas où une source est manquante ou invalide
        audio_valid = audio_probs is not None and len(audio_probs) == len(self.AUDIO_LABELS_ORDER)
        video_valid = video_probs is not None and len(video_probs) == len(self.VIDEO_LABELS_ORDER)
        
        if not audio_valid and not video_valid:
            # Retourne neutre par défaut
            default_probs = np.zeros(len(self.UNIFIED_EMOTIONS))
            default_probs[0] = 1.0 # neutral
            return {
                'fused_probs': default_probs,
                'dominant_id': 0,
                'dominant_emotion': 'neutral',
                'confidence': 1.0
            }
            
        # Alignement des probabilités vidéo sur l'ordre unifié
        aligned_video_probs = np.zeros(len(self.UNIFIED_EMOTIONS), dtype=np.float32)
        
        if video_valid:
            for i, label in enumerate(self.VIDEO_LABELS_ORDER):
                unified_index = self.UNIFIED_EMOTIONS.index(label)
                aligned_video_probs[unified_index] = video_probs[i]

        # Alignement des probabilités audio sur l'ordre unifié
        aligned_audio_probs = np.zeros(len(self.UNIFIED_EMOTIONS), dtype=np.float32)
        
        if audio_valid:
            for i, label in enumerate(self.AUDIO_LABELS_ORDER):
                unified_index = self.UNIFIED_EMOTIONS.index(label)
                aligned_audio_probs[unified_index] = audio_probs[i]
        
        # Calcul de la fusion
        final_probs = np.zeros(len(self.UNIFIED_EMOTIONS), dtype=np.float32)
        
        # Determinons les poids effectifs pour cette itération
        current_audio_weight = self.audio_weight
        current_video_weight = self.video_weight
        neutral_bias = 0.0
        
        if ignore_audio:
            current_audio_weight = 0.0
            # Modif: on ne fait pas confiance à 100% à la vidéo si on est silencieux, 
            # on ajoute un biais neutre ("si on ne parle pas, on est peut-être neutre")
            current_video_weight = 0.7 
            neutral_bias = 0.3
            
            # Cas limite: si video n'est pas valide mais qu'on doit ignorer l'audio,
            # on est embêté. On fallback sur audio quand même? ou on renvoie neutre?
            # Pour l'instant, si video invalide et ignore_audio=True, on laisse faire la logique standard (audio seul ou neutre)
            if not video_valid:
                # Si pas de vidéo, on ne peut pas l'utiliser à 100%. On garde les poids par défaut ou on force audio?
                # Le user veut "only video when silence". Si pas de video, alors... rien?
                # On va dire que si pas de video, on retourne neutre si silence.
                if audio_valid:
                     # Si silence mais pas de vidéo, alors Neutre est mieux que "Sad" aléatoire.
                    pass 
        
        if audio_valid and video_valid:
             final_probs = (aligned_audio_probs * current_audio_weight) + (aligned_video_probs * current_video_weight)
        elif audio_valid:
            # Si on doit ignorer l'audio (silence) et qu'on n'a QUE de l'audio...
            if ignore_audio:
                 # On retourne Neutre
                 final_probs[0] = 1.0 # Index 0 = neutral dans unified? Vérifions.
                 # UNIFIED_EMOTIONS = ['neutral', ...] -> Oui
            else:
                 final_probs = aligned_audio_probs
        elif video_valid:
            if ignore_audio:
                # Si on ignore l'audio, on applique le poids réduit sur la vidéo pour laisser place au biais neutre
                final_probs = aligned_video_probs * current_video_weight
            else:
                final_probs = aligned_video_probs
        
        # Application du biais neutre
        if neutral_bias > 0:
            final_probs[0] += neutral_bias
            
        # Normalisation finale par sécurité (somme = 1)
        if np.sum(final_probs) > 0:
            final_probs /= np.sum(final_probs)
            
        dominant_idx = np.argmax(final_probs)

        # print("DEBUG: Fuse method reached end, attempting to log...")
        logger.debug(f"Tab prob fusion: {final_probs}")
        logger.debug(f"emotion: {self.UNIFIED_EMOTIONS[dominant_idx]}\n")
        
        return {
            'fused_probs': final_probs,
            'dominant_id': dominant_idx,
            'dominant_emotion': self.UNIFIED_EMOTIONS[dominant_idx],
            'confidence': float(final_probs[dominant_idx])
        }
