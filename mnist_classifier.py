import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Conv2D, MaxPool2D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import os
import time

#Set the random seed to ensure reproducible results
np.random.seed(42)
tf.random.set_seed(42)

# Chinese
#plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class MNISTClassifier:
    def __init__(self, model_name='mnist_cnn.h5'):
        self.model_name = model_name
        self.model = None
        self.history = None
        self.training_time = None
        
    def load_and_preprocess_data(self, use_data_augmentation=True):
        """Load and preprocess the MNIST dataset"""
        print("Loading and preprocessing data...")
        

        (self.x_train, self.y_train), (self.x_test, self.y_test) = tf.keras.datasets.mnist.load_data()
        
        
        self.x_train = self.x_train.astype('float32') / 255
        self.x_test = self.x_test.astype('float32') / 255
        
        
        self.y_train_orig = self.y_train.copy()
        self.y_test_orig = self.y_test.copy()
        
      
        self.x_train = self.x_train.reshape(self.x_train.shape[0], 28, 28, 1)
        self.x_test = self.x_test.reshape(self.x_test.shape[0], 28, 28, 1)
        
        
        self.y_train = to_categorical(self.y_train, 10)
        self.y_test = to_categorical(self.y_test, 10)
        
        if use_data_augmentation:
            self.datagen = ImageDataGenerator(
                rotation_range=10,
                zoom_range=0.1,
                width_shift_range=0.1,
                height_shift_range=0.1
            )
            self.datagen.fit(self.x_train)
            

        print("Data preprocessing completed!")
        print(f"Training set shape: {self.x_train.shape}")
        print(f"Test set shape: {self.x_test.shape}")

    def build_advanced_model(self):
        """Build an enhanced CNN model"""
        print("Building model...")
        
        model = Sequential([
            #First convolutional block
            Conv2D(32, (3, 3), padding='same', input_shape=(28, 28, 1)),
            BatchNormalization(),
            Conv2D(32, (3, 3), padding='same', activation='relu'),
            BatchNormalization(),
            MaxPool2D(pool_size=(2, 2)),
            Dropout(0.25),
            
            #Second convolutional block
            Conv2D(64, (3, 3), padding='same', activation='relu'),
            BatchNormalization(),
            Conv2D(64, (3, 3), padding='same', activation='relu'),
            BatchNormalization(),
            MaxPool2D(pool_size=(2, 2)),
            Dropout(0.25),
            
            #Third convolutional block
            Conv2D(128, (3, 3), padding='same', activation='relu'),
            BatchNormalization(),
            Conv2D(128, (3, 3), padding='same', activation='relu'),
            BatchNormalization(),
            MaxPool2D(pool_size=(2, 2)),
            Dropout(0.25),
            
            #Fully Connected Layer,
            Flatten(),
            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(10, activation='softmax')
        ])
        
        self.model = model
        print("Model construction is complete!")
        self.model.summary()
        
    def train_model(self, epochs=1, batch_size=128, use_data_augmentation=True):
        """Training model"""
        print("Start training model...")
        
        #Set callback function
        callbacks = [
            ModelCheckpoint(
                self.model_name,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
      
        start_time = time.time()
        
        #training model
        if use_data_augmentation:
            self.history = self.model.fit(
                self.datagen.flow(self.x_train, self.y_train, batch_size=batch_size),
                epochs=epochs,
                validation_data=(self.x_test, self.y_test),
                callbacks=callbacks
            )
        else:
            self.history = self.model.fit(
                self.x_train, self.y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(self.x_test, self.y_test),
                callbacks=callbacks
            )
        
        self.training_time = time.time() - start_time
        print(f"\nModel training completed! Total training time: {self.training_time:.2f} seconds")

    def evaluate_model(self):
        """Evaluating model performance"""
        print("\nEvaluating model performance...")
        
        #loading best model
        self.model = load_model(self.model_name)
        
        #Calculate the test set accuracy
        test_loss, test_acc = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        print(f"Test set accuracy: {test_acc*100:.2f}%")
        
        #Get prediction results
        y_pred = self.model.predict(self.x_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        #Generate confusion matrix
        cm = confusion_matrix(self.y_test_orig, y_pred_classes)
        
        #Print Classification Report
        print("\nClassification Report:")
        print(classification_report(self.y_test_orig, y_pred_classes))
        
        return cm
        
    def visualize_results(self, cm):
        """Visualize training results and model performance"""

        plt.figure(figsize=(15, 5))
        


        # 1. Training Accuracy History
        plt.subplot(1, 3, 1)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Era')
        plt.ylabel('Accuracy')
        plt.legend()

        # 2. Training Loss History
        plt.subplot(1, 3, 2)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Era')
        plt.ylabel('Loss')
        plt.legend()

        # 3. Confusion Matrix
        plt.subplot(1, 3, 3)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Class')
        plt.ylabel('True Class')

        plt.tight_layout()
        plt.savefig('training_metrics.png')
        plt.show()

        # Second Chart: Prediction Example
        plt.figure(figsize=(15, 3))
        n_samples = 10
        samples_idx = np.random.randint(0, len(self.x_test), n_samples)
        predictions = self.model.predict(self.x_test[samples_idx])
        pred_classes = np.argmax(predictions, axis=1)
        true_classes = self.y_test_orig[samples_idx]

        for i in range(n_samples):
            plt.subplot(1, 10, i+1)
            plt.imshow(self.x_test[samples_idx[i]].reshape(28, 28), cmap='gray')
            color = 'green' if pred_classes[i] == true_classes[i] else 'red'
            plt.title(f'预测:{pred_classes[i]}\n实际:{true_classes[i]}', 
                     color=color, 
                     fontsize=8)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('prediction_examples.png')
        plt.show()

        plt.tight_layout()
        plt.savefig('prediction_examples.png')
        plt.show()

    def save_training_report(self):
        """Save training report"""
        report = {
        "Model name": self.model_name,
        "Training time": f"{self.training_time:.2f} seconds",
        "Final training accuracy": f"{self.history.history['accuracy'][-1]*100:.2f}%",
        "Final validation accuracy": f"{self.history.history['val_accuracy'][-1]*100:.2f}%",
        "Best validation accuracy": f"{max(self.history.history['val_accuracy'])*100:.2f}%",
        "Total training rounds": len(self.history.history['accuracy']),
        "Model parameters": self.model.count_params()
        }

        # Save the report to a CSV file
        pd.DataFrame([report]).to_csv('training_report.csv', index=False)
        print("\nTraining report saved to training_report.csv")

def main():
    # Create a model instance
    classifier = MNISTClassifier()

    # Preprocess data
    classifier.load_and_preprocess_data()

    # Build the model
    classifier.build_advanced_model()

    # Train the model
    classifier.train_model()

    # Evaluate the model
    confusion_mat = classifier.evaluate_model()

    # Visualize the results
    classifier.visualize_results(confusion_mat)

    # Save the training report
    classifier.save_training_report()

if __name__ == '__main__':
    main()
       