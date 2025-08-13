# iiiidentify.py
import os
import shutil
import numpy as np
from PIL import Image
import cv2
from ultralytics import YOLO
from deepface import DeepFace
import tempfile
import time
from imgaug import augmenters as iaa
import random
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from typing import  Union
import logging
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FaceDetector:
    """Handles face detection using YOLOv8"""

    def __init__(self):
        self.model = self._load_yolo_model()
        self.min_face_size = 30  # Minimum face width/height in pixels
        self.confidence_threshold = 0.6 # Minimum detection confidence
        self.metrics = {
            'detection_times': [],
            'total_detections': 0,
            'valid_detections': 0
        }

    def _load_yolo_model(self):
        """Load YOLOv8 face detection model"""
        try:
            return YOLO('yolov8m-face.pt')
        except Exception as e:
            print(f"Failed to load YOLO model: {str(e)}")
            return None

    def detect_faces(self, frame):
        """Detect faces in a frame"""
        if self.model is None:
            return []
        
        start_time = time.time()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb_frame, verbose=False)[0]
        self.metrics['detection_times'].append(time.time() - start_time)
        
        valid_faces = []
        for box in results.boxes:
            self.metrics['total_detections'] += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            
            if conf >= self.confidence_threshold:
                face_width = x2 - x1
                face_height = y2 - y1
                if face_width >= self.min_face_size and face_height >= self.min_face_size:
                    self.metrics['valid_detections'] += 1
                    face_img = rgb_frame[y1:y2, x1:x2]
                    preprocessed_face = self._preprocess_face(face_img)
                    valid_faces.append({
                        'coords': (x1, y1, x2, y2),
                        'confidence': conf,
                        'face_img': preprocessed_face
                    })
        
        return valid_faces

    def get_detection_accuracy(self):
        """Calculate YOLO detection accuracy"""
        if self.metrics['total_detections'] == 0:
            return 0
        return self.metrics['valid_detections'] / self.metrics['total_detections']

    def get_avg_detection_time(self):
        """Calculate average detection time"""
        if not self.metrics['detection_times']:
            return 0
        return sum(self.metrics['detection_times']) / len(self.metrics['detection_times'])
    
    # def _preprocess_face(self, face_img: Union[np.ndarray, Image.Image]) -> np.ndarray:
    #     """Preprocess face image for recognition with better type handling"""
    #     try:
    #         if isinstance(face_img, np.ndarray):
    #             if len(face_img.shape) == 2:
    #                 face_img = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)
    #             elif face_img.shape[2] == 4:
    #                 face_img = face_img[..., :3]
    #             elif face_img.shape[2] == 3:
    #                 face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    #             face_img = Image.fromarray(face_img)
            
    #         if not isinstance(face_img, Image.Image):
    #             raise ValueError("Input must be numpy array or PIL Image")
                
    #         if face_img.mode != 'RGB':
    #             face_img = face_img.convert('RGB')
            
    #         target_size = (224, 224)
    #         face_img = face_img.resize(target_size, Image.LANCZOS)
    #         return np.array(face_img)
            
    #     except Exception as e:
    #         logger.error(f"Face preprocessing failed: {str(e)}")
    #         raise
    
    def _preprocess_face(self, face_img):
        """Minimal preprocessing - only resize"""
        # Convert to PIL Image if it's numpy array
        if isinstance(face_img, np.ndarray):
            # Handle grayscale images
            if len(face_img.shape) == 2:
                face_img = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)
            # Handle BGR images
            elif face_img.shape[2] == 3:
                face_img = cv2.cvtColor(face_img, cv2.COLOR_BGRA2RGB)
            face_img = Image.fromarray(face_img)
        
        # Ensure RGB format
        if face_img.mode != 'RGB':
            face_img = face_img.convert('RGB')
        
        # Only resize without any enhancements
        target_size = (224, 224)
        face_img = face_img.resize(target_size, Image.LANCZOS)
        return np.array(face_img)
    
    # def _preprocess_face(self, face_img):
    #     """Preprocess individual face image with robust color handling"""
    #     # Convert to PIL Image if it's numpy array
    #     if isinstance(face_img, np.ndarray):
    #         # Handle grayscale images
    #         if len(face_img.shape) == 2:
    #             face_img = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)
    #         # Handle BGR images
    #         elif face_img.shape[2] == 3:
    #             face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    #         face_img = Image.fromarray(face_img)
        
    #     # Ensure RGB format
    #     if face_img.mode != 'RGB':
    #         face_img = face_img.convert('RGB')
        
    #     # Resize and apply enhancements
    #     target_size = (224, 224)
    #     face_img = face_img.resize(target_size, Image.LANCZOS)
    #     face_img = np.array(face_img)
        
    #     # Gamma correction
    #     gamma = 1.0
    #     look_up_table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
    #                             for i in np.arange(0, 256)]).astype("uint8")
    #     face_img = cv2.LUT(face_img, look_up_table)

    #     # Sharpening
    #     kernel = np.array([[0, -1, 0],
    #                     [-1, 5, -1],
    #                     [0, -1, 0]])
    #     face_img = cv2.filter2D(face_img, -1, kernel)
        
    #     return face_img
    
    # def _preprocess_face(self, face_img):
    #     """Preprocess face image for recognition"""
    #     if isinstance(face_img, np.ndarray):
    #         if len(face_img.shape) == 2:
    #             face_img = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)
    #         elif face_img.shape[2] == 3:
    #             face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    #         face_img = Image.fromarray(face_img)
        
    #     if face_img.mode != 'RGB':
    #         face_img = face_img.convert('RGB')

    #     target_size = (224, 224)
    #     face_img = face_img.resize(target_size, Image.LANCZOS)
    #     return np.array(face_img)

    # def _preprocess_face(self, face_img):
    #     """Preprocess individual face image"""
    #     if isinstance(face_img, np.ndarray):
    #         face_img = Image.fromarray(face_img)
        
    #     target_size = (224, 224)
    #     face_img = face_img.resize(target_size, Image.LANCZOS)
    #     face_img = np.array(face_img)
        
    #     # Gamma correction
    #     gamma = 1.5
    #     look_up_table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in np.arange(0, 256)]).astype("uint8")
    #     face_img = cv2.LUT(face_img, look_up_table)

    #     # Sharpening
    #     kernel = np.array([[0, -1, 0],
    #                    [-1, 5, -1],
    #                    [0, -1, 0]])
    #     face_img = cv2.filter2D(face_img, -1, kernel)

    #     return face_img

class FaceRecognizer:
    """Handles face recognition using DeepFace with augmentation and training"""

    def __init__(self):
        self.known_names = []
        self.known_embeddings = []
        self.employee_embeddings = {}
        self.classifier = None
        self.similarity_threshold = 0.65
        self.metrics = {
            'inference_times': [],
            'true_positives': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'true_negatives': 0,
            'training_history': []
        }
        
        # Augmentation pipeline
        self.augmenter = iaa.Sequential([
            iaa.Fliplr(0.5),
            iaa.Affine(
                rotate=(-20, 20),
                scale=(0.9, 1.1),
                translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)}
            ),
            iaa.GaussianBlur(sigma=(0, 1.0)),
            iaa.AdditiveGaussianNoise(scale=(0, 0.05*255)),
            iaa.Multiply((0.8, 1.2)),
            iaa.LinearContrast((0.8, 1.2)),
        ])

    def load_employee_database(self, db_path="./database2"):
        """Load employee database with augmentation"""
        self.known_names = []
        self.known_embeddings = []
        self.employee_embeddings = {}
        
        if not os.path.exists(db_path):
            os.makedirs(db_path, exist_ok=True)
            return

        os.makedirs("./embeddings", exist_ok=True)
        os.makedirs("./augmented", exist_ok=True)
        
        for root, dirs, files in os.walk(db_path):
            for emp_file in files:
                if emp_file.lower().endswith(('.jpg', '.png', '.jpeg')):
                    try:
                        emp_name = os.path.basename(root)
                        original_name = f"{emp_name}_{os.path.splitext(emp_file)[0]}"
                        img_path = os.path.join(root, emp_file)
                        
                        # Load original image
                        original_img = Image.open(img_path)
                        
                        # Generate augmented versions (5 augmented + 1 original)
                        augmented_imgs = self._generate_augmented_images(original_img, num_augmentations=5)
                        all_imgs = [original_img] + augmented_imgs
                        
                        # Process all images
                        for idx, img in enumerate(all_imgs):
                            img_name = original_name if idx == 0 else f"{original_name}_aug{idx}"
                            embedding_path = f"./embeddings/{img_name}_db.npy"
                            
                            # Save augmented images for reference
                            if idx > 0:
                                img.save(f"./augmented/{img_name}.jpg")
                            
                            # Get or create embedding
                            if os.path.exists(embedding_path):
                                embedding = np.load(embedding_path)
                            else:
                                embedding = self.extract_embedding(img)
                                if embedding is not None:
                                    np.save(embedding_path, embedding)
                            
                            if embedding is not None:
                                self.known_names.append(emp_name)
                                self.known_embeddings.append(embedding)
                                
                                if emp_name not in self.employee_embeddings:
                                    self.employee_embeddings[emp_name] = []
                                self.employee_embeddings[emp_name].append(embedding)
                                
                                # Save to known folder
                                os.makedirs("./known", exist_ok=True)
                                img.save(f"./known/{img_name}_db.jpg")
                                
                    except Exception as e:
                        print(f"Error processing {emp_file}: {str(e)}")
        
        # Train classifier after loading database
        if len(self.employee_embeddings) > 0:
            self.train_classifier()

    def _generate_augmented_images(self, img, num_augmentations=5):
        """Generate augmented versions of an image"""
        augmented_imgs = []
        img_np = np.array(img)
        
        for _ in range(num_augmentations):
            augmented_img = self.augmenter.augment_image(img_np)
            augmented_imgs.append(Image.fromarray(augmented_img))
            
        return augmented_imgs

    def extract_embedding(self, face_img):
        """Improved embedding extraction with enhanced preprocessing"""
        try:
            if isinstance(face_img, Image.Image):
                face_img = np.array(face_img)
            
            # Convert image format if needed
            if face_img.shape[-1] == 4:
                face_img = face_img[..., :3]
            elif len(face_img.shape) == 2 or face_img.shape[-1] == 1:
                face_img = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)
            
            # Resize and normalize
            if face_img.shape[0] < 112 or face_img.shape[1] < 112:
                scale_factor = max(112/face_img.shape[0], 112/face_img.shape[1])
                face_img = cv2.resize(face_img, (0,0), fx=scale_factor, fy=scale_factor)
            
            # Enhanced preprocessing
            face_img = cv2.normalize(face_img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
            face_img = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)  # DeepFace expects BGR
            
            start_time = time.time()
            embedding_obj = DeepFace.represent(
                img_path=face_img,
                model_name='ArcFace',
                enforce_detection=False,
                detector_backend='skip',
                align=True
            )
            self.metrics['inference_times'].append(time.time() - start_time)
            
            if isinstance(embedding_obj, list):
                embedding = embedding_obj[0]['embedding']
            else:
                embedding = embedding_obj['embedding']
                
            return np.array(embedding).flatten()
            
        except Exception as e:
            print(f"Embedding extraction failed: {str(e)}")
            return None

    def train_classifier(self, model_path="./models/face_classifier.pkl"):
        """Train SVM classifier on the embeddings"""
        os.makedirs("./models", exist_ok=True)
        
        if len(self.employee_embeddings) == 0:
            print("No embeddings available for training")
            return
        
        # Prepare data
        X = []
        y = []
        for emp_name, embeddings in self.employee_embeddings.items():
            for emb in embeddings:
                X.append(emb)
                y.append(emp_name)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=64
        )
        
        # Train SVM classifier
        self.classifier = SVC(kernel='linear', probability=True, C=1.0)
        self.classifier.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        self.metrics['training_history'].append({
            'timestamp': time.time(),
            'accuracy': accuracy,
            'num_samples': len(X),
            'num_classes': len(self.employee_embeddings)
        })
        
        # Save model
        joblib.dump(self.classifier, model_path)
        print(f"Classifier trained with accuracy: {accuracy:.2%}")

    def recognize_face(self, face_img):
        """Recognize face using both similarity and classifier"""
        embedding = self.extract_embedding(face_img)
        if embedding is None:
            return None, 0
        
        # Option 1: Use classifier if available
        if self.classifier is not None:
            try:
                proba = self.classifier.predict_proba([embedding])[0]
                max_idx = np.argmax(proba)
                confidence = proba[max_idx]
                if confidence >= self.similarity_threshold:
                    name = self.classifier.classes_[max_idx]
                    return name, float(confidence)
            except:
                pass
        
        # Option 2: Fallback to cosine similarity
        max_similarity = 0
        best_match = None
        
        for emp_name, embeddings in self.employee_embeddings.items():
            for known_emb in embeddings:
                similarity = self._cosine_similarity(embedding, known_emb)
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_match = emp_name
        
        if max_similarity >= self.similarity_threshold:
            return best_match, max_similarity
        return None, max_similarity

    def _cosine_similarity(self, emb1, emb2):
        """Calculate cosine similarity between two embeddings"""
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

    def get_recall(self):
        tp = self.metrics['true_positives']
        fn = self.metrics['false_negatives']
        if tp + fn == 0:
            return 0
        return tp / (tp + fn)

    def reset_metrics(self):
        """Reset all recognition metrics"""
        self.metrics = {
            'inference_times': [],
            'true_positives': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'true_negatives': 0,
            'training_history': self.metrics.get('training_history', [])
        }

    def get_precision(self):
        tp = self.metrics['true_positives']
        fp = self.metrics['false_positives']
        if tp + fp == 0:
            return 0
        return tp / (tp + fp)

    def get_f1_score(self):
        precision = self.get_precision()
        recall = self.get_recall()
        if precision + recall == 0:
            return 0
        return 2 * (precision * recall) / (precision + recall)

    def get_avg_inference_time(self):
        if not self.metrics['inference_times']:
            return 0
        return sum(self.metrics['inference_times']) / len(self.metrics['inference_times'])

class FaceRecognitionSystem:
    """Main system class that coordinates all components"""

    def __init__(self):
        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer()
        self.total_known = 0
        self.total_unknown = 0
        self.processed_video_path = None
        self._setup_directories()

    def _setup_directories(self):
        """Initialize required directories"""
        directories = ["./faces", "./known", "./unknown", "./embeddings", "./database2", "./augmented", "./models"]
        for dir_path in directories:
            os.makedirs(dir_path, exist_ok=True)
        
        for folder in ["./faces", "./unknown"]:
            for item in os.listdir(folder):
                item_path = os.path.join(folder, item)
                if os.path.isfile(item_path):
                    os.unlink(item_path)
        
        self._cleanup_old_files()
        self.recognizer.load_employee_database()

    def _cleanup_old_files(self):
        """Cleanup files with old naming format"""
        known_dir = "./known"
        if os.path.exists(known_dir):
            for filename in os.listdir(known_dir):
                if "_db.jpg" in filename:
                    try:
                        os.remove(os.path.join(known_dir, filename))
                    except:
                        continue

    def process_video(self, video_path, frame_interval=5, similarity_threshold=0.6):
        """Main video processing pipeline"""
        self.total_known = 0
        self.total_unknown = 0
        self.recognizer.similarity_threshold = similarity_threshold
        
        # Reset metrics
        self.detector.metrics = {
            'detection_times': [],
            'total_detections': 0,
            'valid_detections': 0
        }
        self.recognizer.metrics = {
            'inference_times': [],
            'true_positives': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'true_negatives': 0
        }
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Create temporary output file
        temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        self.processed_video_path = temp_output.name
        temp_output.close()
        
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(self.processed_video_path, fourcc, fps, (frame_width, frame_height))

        processed_faces = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if frame_count % frame_interval != 0:
                out.write(frame)
                continue

            output_frame = frame.copy()
            faces = self.detector.detect_faces(frame)
            
            for face in faces:
                x1, y1, x2, y2 = face['coords']
                face_img = face['face_img']
                conf = face['confidence']
                
                try:
                    # Save face image for debugging
                    face_path = f"./faces/face_{processed_faces}.jpg"
                    Image.fromarray(face_img).save(face_path)
                    
                    # Recognize face
                    name, similarity = self.recognizer.recognize_face(face_img)
                    
                    if name and similarity >= similarity_threshold:
                        self.total_known += 1
                        self.recognizer.metrics['true_positives'] += 1
                        label = f"{name.split('_')[0]} ({similarity:.2f})"
                        color = (0, 255, 0)
                        Image.fromarray(face_img).save(
                            f"./known/{name}_{self.total_known}_{similarity:.2f}.jpg")
                    else:
                        self.total_unknown += 1
                        if name:  # False positive
                            self.recognizer.metrics['false_positives'] += 1
                        else:  # False negative
                            self.recognizer.metrics['false_negatives'] += 1
                        label = f"Unknown (YOLO: {conf:.2f})"
                        color = (0, 0, 255)
                        Image.fromarray(face_img).save(
                            f"./unknown/unknown_{self.total_unknown}.jpg")
                    
                    # Draw bounding box and label
                    cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(output_frame, label, (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    cv2.putText(output_frame, f"YOLO: {conf:.2f}", (x1, y1-30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    processed_faces += 1
                        
                except Exception as e:
                    print(f"Skipping face: {str(e)}")
                    cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(output_frame, "Skipped", (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            out.write(output_frame)

        cap.release()
        out.release()
        return processed_faces

    def train_model(self, epochs=60, learning_rate=0.0001, batch_size=16):
        """Train the recognition model with given parameters"""
        # This is a placeholder - in a real implementation you would:
        # 1. Prepare the dataset
        # 2. Create a neural network
        # 3. Train with the given parameters
        # 4. Save the model
        
        # For now we'll just update our SVM classifier
        self.recognizer.train_classifier()
        
        return {
            'status': 'success',
            'epochs': epochs,
            'learning_rate': learning_rate,
            'batch_size': batch_size,
            'accuracy': self.recognizer.metrics['training_history'][-1]['accuracy']
        }

    def get_known_names(self):
        return list(set([name.split('_')[0] for name in self.recognizer.known_names]))

    def get_yolo_metrics(self):
        return {
            'accuracy': self.detector.get_detection_accuracy(),
            'avg_detection_time': self.detector.get_avg_detection_time(),
            'total_detections': self.detector.metrics['total_detections'],
            'valid_detections': self.detector.metrics['valid_detections']
        }

    def get_arcface_metrics(self):
        metrics = {
            'avg_similarity': self.get_average_similarity(),
            'recall': self.recognizer.get_recall(),
            'precision': self.recognizer.get_precision(),
            'f1_score': self.recognizer.get_f1_score(),
            'avg_inference_time': self.recognizer.get_avg_inference_time(),
            'true_positives': self.recognizer.metrics.get('true_positives', 0),
            'false_positives': self.recognizer.metrics.get('false_positives', 0),
            'false_negatives': self.recognizer.metrics.get('false_negatives', 0)
        }
        
        # Handle training history safely
        if hasattr(self.recognizer, 'metrics') and 'training_history' in self.recognizer.metrics:
            metrics['training_accuracy'] = self.recognizer.metrics['training_history'][-1]['accuracy'] if self.recognizer.metrics['training_history'] else 0
        else:
            metrics['training_accuracy'] = 0
            
        return metrics
    
    def get_average_similarity(self):
        scores = []
        known_dir = "./known"
        
        if os.path.exists(known_dir):
            for filename in os.listdir(known_dir):
                if not filename.endswith(".jpg") or filename.endswith("_db.jpg"):
                    continue
                    
                try:
                    parts = filename[:-4].split('_')
                    if len(parts) >= 3:
                        similarity = float(parts[-1])
                        scores.append(similarity)
                except:
                    continue
                    
        return np.mean(scores) if scores else 0
    
    def get_similarity_scores(self):
        """Get all similarity scores from recognized faces"""
        scores = []
        known_dir = "./known"
        
        if os.path.exists(known_dir):
            for filename in os.listdir(known_dir):
                if not filename.endswith(".jpg") or filename.endswith("_db.jpg"):
                    continue
                    
                try:
                    parts = filename[:-4].split('_')
                    if len(parts) >= 3:
                        name = '_'.join(parts[:-1])
                        similarity = float(parts[-1])
                        scores.append((name, similarity))
                except:
                    continue
                    
        return scores

    def reset(self):
        """Reset the system state"""
        self.total_known = 0
        self.total_unknown = 0
        self.recognizer.known_names = []
        self.recognizer.known_embeddings = []
        self.recognizer.employee_embeddings = {}
        self.processed_video_path = None
        self.recognizer.metrics = {
            'inference_times': [],
            'true_positives': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'true_negatives': 0,
            'training_history': self.recognizer.metrics.get('training_history', [])
        }
        self._setup_directories()