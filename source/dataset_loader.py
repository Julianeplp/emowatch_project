import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import json
import cv2


class datasetLoader:
    def __init__(self, dataset_name, dataset_path = "./data/dataset", img_size=(48,48), img_color='L', seed = 42):
        self.img_size = img_size
        self.img_color = img_color
        self.dataset_path = os.path.join(dataset_path, dataset_name)
        self._models_path = "./models"
        self._models_dataset_path = os.path.join(self._models_path, dataset_name)
        self.seed = seed

    def getClassNames(self):
        """
        Get the class names from the dataset from the class_names.json file.
        Returns:
            list: List of class names.
        """
        json_path = os.path.join(self.dataset_path, "class_names.json")
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Class names JSON file not found: {json_path}")
        with open(json_path, 'r') as f:
            class_names_dict = json.load(f)
            class_names = [class_names_dict[str(i)] for i in range(len(class_names_dict))]

        return class_names  
    
    def initClassNamesJson(self, class_to_idx):
        """
        Initialize the class names JSON file with the id and class name mapping.
        Args:
            class_to_idx (dict): Dictionary mapping class names to indices.
        Returns:
            None
        """
        class_names = sorted(class_to_idx.keys())
        class_names_dict = {idx: cls for idx, cls in enumerate(class_names)}
        
        json_path = os.path.join(self.dataset_path, "class_names.json")
        with open(json_path, 'w') as f:
            json.dump(class_names_dict, f, indent=4)
        
        print(f"Class names JSON file created at {json_path}")

    def _binarize_image(self, img_path, output_path=None, threshold='otsu'):
        """
        Binarise une image en niveaux de gris en utilisant OpenCV.
        Si threshold est 'otsu', utilise le seuillage d'Otsu.
        Sinon, utilise le seuil manuel fourni.
        """

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if threshold == 'otsu':
            _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)

        return binary

    def _simple_binarize(self, img_path, threshold=128, tolerance=20):
        """
        Binarise une image en niveaux de gris.
        Les pixels proches de 0 deviennent 0, proches de 255 deviennent 255.
        Tout ce qui est entre les deux dépend d'un seuil et d'une tolérance.
        """
        img = Image.open(img_path).convert('L')  # 'L' = niveaux de gris
        img_array = np.array(img)

        # Appliquer le seuillage manuel
        binary = np.where(img_array > (255 - tolerance), 255, 
                np.where(img_array < tolerance, 0, 
                np.where(img_array > threshold, 255, 0))).astype(np.uint8)

        return Image.fromarray(binary)

    def binarizeDataset(self, dataset_path=None):
        """
        Binarize the dataset by converting images to binary format.
        If dataset_path is not provided, use the default dataset path.
        """
        if dataset_path is None:
            dataset_path = self.extrated_images_path
        
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
        if not os.path.exists(self.binarized_images_path):
            os.makedirs(self.binarized_images_path)

        total = 0

        for cls in tqdm(os.listdir(dataset_path), desc="Binarizing images"):
            cls_folder = os.path.join(dataset_path, cls)
            if not os.path.isdir(cls_folder):
                continue
            for fname in os.listdir(cls_folder):
                fpath = os.path.join(cls_folder, fname)
                try:
                    binary_img = self._simple_binarize(fpath)
                    output_folder = os.path.join(self.binarized_images_path, cls)
                    if not os.path.exists(output_folder):
                        os.makedirs(output_folder)
                    output_path = os.path.join(output_folder, fname.replace('jpg', 'png'))
                    binary_img.save(output_path)
                    total += 1
                except Exception as e:
                    print(f"Error processing {fpath}: {e}")
        
        print(f"Total images binarized: {total}")
    
    def _loadFolder(self, path):
        """
        Load the dataset from the specified path.

        Args:
            path (str): Path to the dataset folder.

        Returns:
            X (np.ndarray): Array of images.
            y (np.ndarray): Array of labels.
            class_to_idx (dict): Dictionary mapping class names to indices.
        """

        X = []
        y = []
        class_names = sorted(os.listdir(path))
        class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

        for cls in tqdm(class_names, desc="Loading classes"):
            cls_folder = os.path.join(path, cls)
            if not os.path.isdir(cls_folder):
                continue
            for fname in os.listdir(cls_folder):
                fpath = os.path.join(cls_folder, fname)
                try:
                    img = Image.open(fpath).convert(self.img_color)
                    img = img.resize(self.img_size)
                    X.append(np.array(img))
                    y.append(class_to_idx[cls])
                except Exception as e:
                    print(f"Erreur avec {fpath}: {e}")
        
        return np.array(X), np.array(y), class_to_idx
    
    def _loadDatasetFromFolder(self, flatten, binarized):
        """
        Load the dataset from the specified path.

        Args:
            flatten (bool): If True, flatten the images to 1D arrays.

        Returns:
            - X (np.ndarray): Array of training images.
            - y (np.ndarray): Array of testing labels.
            - class_to_idx (dict): Dictionary mapping class names to indices.
        """

        if binarized:
            print("Loading binarized images from the dataset...")
            path = self.binarized_images_path
            if not os.path.exists(path):
                print("Binarized images not found, extracting original images instead.")
                self.binarizeDataset()
        else:
            print("Loading original images from the dataset...")
            path = self.dataset_path

        X, y, class_to_idx = self._loadFolder(path)

        if flatten:
            X = X.reshape(X.shape[0], -1)

        return X, y, class_to_idx

    def _saveDataset(self, X, y, file_name):
        """
        Save the dataset to a .npz file.

        Args:
            X (np.ndarray): Array of training images.
            y (np.ndarray): Array of testing labels.
            file_name (str): Name of the file to save the dataset.
        """
        path = os.path.join(self.dataset_path, file_name)

        np.savez(path, X=X, y=y)
        print(f"Dataset saved to {path}")

    def loadDatasetFromFile(self, file_name):
        """
        Load the dataset from a .npz file.
        Returns:
            - X (np.ndarray): Array of training images.
            - y (np.ndarray): Array of training labels.
        """
        path = os.path.join(self.dataset_path, file_name)

        if os.path.exists(path):
            data = np.load(path, allow_pickle=True)
            X = data['X']
            y = data['y']
            print(f"Dataset loaded from {path}")
            return X, y
        else:
            raise FileNotFoundError(f"Dataset file not found: {path}")
        
    def loadDataset(self, flatten=True, binarized=False):
        """
        Load the dataset, either from a file or by extracting images.

        Args:
            flatten (bool): If True, flatten the images to 1D arrays.

        Returns:
            - X (np.ndarray): Array of training images.
            - y (np.ndarray): Array of training labels.
        """

        filename = "dataset"

        extension = ".npz"
        if flatten:
            filename += "_flattened"
        if binarized:
            filename += "_binarized"
        filename += extension
        print(f"Looking for dataset file: {filename}")

        path_dataset = os.path.join(self.dataset_path, filename)
        path_class_names = os.path.join(self.dataset_path, "class_names.json")

        if os.path.exists(path_dataset) and os.path.exists(path_class_names):
            print("Dataset file and class names JSON found.")
            print("Loading dataset from file...")
            return self.loadDatasetFromFile(filename)
        else:
            if os.path.exists(path_dataset):
                print(f"Dataset file {filename} found, but class names JSON not found.")
            else:
                print(f"Dataset file {filename} not found.")
            print("Extracting images from the dataset...")
            X, y, class_to_idx = self._loadDatasetFromFolder(flatten, binarized)
            self.initClassNamesJson(class_to_idx)
            print(f"Saving dataset to file ...")
            self._saveDataset(X, y, filename)
            return X, y
        
    
