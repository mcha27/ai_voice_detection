import librosa
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import RandomOverSampler
from tensorflow.python.keras.utils.np_utils import to_categorical
from tf_keras.models import Sequential
from tf_keras.layers import Conv2D, MaxPooling2D, Activation, Dropout, Flatten, Dense
from tf_keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, f1_score
import seaborn as sns
import sys
import cv2
import os

def clean_validated(dataset):
    df = dataset.dropna(axis=1, how='all')
    for accents in df['accents']:
        if accents == 'India and South Asia (India, Pakistan, Sri Lanka)':
            df['accents'] = df['accents'].str.rsplit('(', n=1).str[0]
    df['accents'] = df['accents'].str.rsplit(',', n=1).str[0]
    df['accents'] = df['accents'].str.rsplit(',', n=1).str[0]
    df['label'] = 'human' #add label
    df.drop(columns=['client_id', 'sentence_id', 'sentence', 'up_votes', 'down_votes', 'locale', 'sentence_domain'], inplace=True)
    return df

def create_mfcc(path, alg):
    if alg == 'nn':
        audio_data, sampling_rate = librosa.load(path, sr=22050)
        mfcc = librosa.feature.mfcc(y=audio_data, sr=sampling_rate, n_mfcc=40)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        return mfcc_scaled
    
    elif alg == '2d':
        audio_data, sampling_rate = librosa.load(path, sr=22050)
        real_spec = np.abs(librosa.stft(audio_data))
        real_spec = librosa.amplitude_to_db(real_spec, ref=np.max)
        fig = plt.figure(figsize=(8, 3))
        fig = librosa.display.specshow(real_spec, sr=sampling_rate)
        #plt.colorbar(format="%+2.0f dB")
        return fig

def remove_white_border(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) 
    _, thresh = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV) 
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    cropped_image = image[y:y+h, x:x+w]
    return cropped_image

def label_encoder(column):
    encode = LabelEncoder().fit(column)
    return encode.transform(column)

def create_cm(y_actual, y_predict):
    cm = confusion_matrix(y_actual, y_predict)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()
    plt.close()

def model_acc(history):
    plt.figure()
    plt.title("Model Accuracy")
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.legend()
    plt.ylim([0, 1])
    plt.show()
    plt.close()

def model_loss(history):
    plt.figure()
    plt.title("Model Loss")
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.legend()
    plt.ylim([0, 1])
    plt.show()
    plt.close()

def plot_roc_curve(y_actual, y_predict):
    fpr, tpr, threshold = roc_curve(y_actual, y_predict)
    plt.plot(fpr, tpr)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.show()
    plt.close()

def detect_AI(filename, model, alg, output_file):
    if alg == 'nn':
        mfccs_features_scaled = create_mfcc(filename, alg)
        mfccs_features_scaled = mfccs_features_scaled.reshape(1, -1)
        result_array = model.predict(mfccs_features_scaled)
        result_classes = ["AI", "HUMAN"]
        result = np.argmax(result_array[0])
        with open(output_file, 'a') as output:
            output.write(filename + " = ")
            output.write(result_classes[result] + "\n")
            output.write("-----------------------------------\n")
            output.close()
    elif alg == '2d':
        create_mfcc(filename, alg)
        plt.savefig('testing.png')
        plt.close()
        image = cv2.imread('testing.png')
        image_cropped = remove_white_border(image)
        pixel_array = np.array(image_cropped)
        pixel_array_shaped = pixel_array.reshape((1, 234, 623, 3))
        result_array = model.predict(pixel_array_shaped)
        result_classes = ["AI", "HUMAN"]
        result = np.argmax(result_array[0])
        with open(output_file, 'a') as output:
            output.write(filename + " = ")
            output.write(result_classes[result] + "\n")
            output.write("-----------------------------------\n")
            output.close()

def main():
    alg = sys.argv[1]
    validated_path = os.path.abspath('..') + '/' + 'audio_recordings/common_voice/validated.tsv'
    validated_path_ai = os.path.abspath('..') + '/' + 'audio_recordings/ai/validated_ai.tsv'
    df = pd.read_csv(validated_path, sep='\t')
    validated_ai = pd.read_csv(validated_path_ai, sep='\t')
    validated_df = clean_validated(df)
    path_one = os.path.abspath('..') + '/' + 'audio_recordings/common_voice/clips_human'
    path_two = os.path.abspath('..') + '/' + 'audio_recordings/ai/clips_ai'
    if (alg == 'nn'):
        data = []
        for file in validated_df['path']:
            path = path_one + '/' + file
            mfcc_scaled = create_mfcc(path, alg)
            data.append(mfcc_scaled)
        for file in validated_ai['path']:
            path = path_two + '/' + file
            mfcc_scaled = create_mfcc(path, alg)
            data.append(mfcc_scaled)
        combined_df = pd.concat([validated_df, validated_ai])
        labels = combined_df['label']

        class_df = pd.DataFrame({'features': data, 'label': labels})
        class_df['label'] = label_encoder(class_df['label'])
        X = np.array(class_df["features"].tolist())
        y = np.array(class_df["label"].tolist())
        ros = RandomOverSampler(random_state=42)
        X_resampled, y_resampled = ros.fit_resample(X, y)
        y_resampled = to_categorical(y_resampled)
        X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)
        num_labels = len(class_df["label"].unique())

        nn = Sequential()
        nn.add(Dense(128, input_shape=(X_train.shape[1], )))
        nn.add(Activation(activation="relu"))
        nn.add(Dropout(0.5))
        nn.add(Dense(256))
        nn.add(Activation(activation="relu"))
        nn.add(Dropout(0.5))
        nn.add(Dense(128))
        nn.add(Activation(activation="relu"))
        nn.add(Dropout(0.5))
        nn.add(Dense(num_labels))
        nn.add(Activation(activation="softmax"))
        nn.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
        nn.summary()

        early = EarlyStopping(monitor="val_loss", patience=10)
        history = nn.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=100, callbacks=[early])

        output_file = os.path.abspath('.') + '/results/nn_results.txt'
        test_loss, test_acc = nn.evaluate(X_test, y_test)

        y_predict= nn.predict(X_test)
        y_predict=np.argmax(y_predict, axis=1)
        y_actual=np.argmax(y_test, axis=1)

        create_cm(y_actual, y_predict)
        model_acc(history)
        model_loss(history)
        plot_roc_curve(y_actual, y_predict)

        with open(output_file, 'a') as output:
            output.write(f'Test Loss: {test_loss}\n')
            output.write(f'Test Accuracy: {test_acc}\n')
            output.write(f'AUC value: {roc_auc_score(y_actual, y_predict)}\n')
            output.write(f'F1-Score: {f1_score(y_actual, y_predict)}\n')
            output.write("-----------------------------------\n")
            output.close()  

        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_1.mp3', nn, 'nn', output_file) #HUMAN
        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_2.wav', nn, 'nn', output_file) #AI
        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_3.wav', nn, 'nn', output_file) #HUMAN
        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_4.wav', nn, 'nn', output_file) #AI
        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_5.wav', nn, 'nn', output_file) #AI
        
    elif (alg == '2d'):
        i = 0
        data = []
        for file in validated_df['path']:
            path = path_one + '/' + file
            #uncomment this block of code to create MFCC images. NOTE: takes some time to run
            #create_mfcc(path, alg) 
            #plt.savefig(f'audio_img/human_audio_img/human_img_{i}')
            #plt.close()
            image = cv2.imread(f'audio_img/human_audio_img/human_img_{i}.png')
            image_cropped = remove_white_border(image)
            pixel_array = np.array(image_cropped)
            data.append(pixel_array / 255)
            i += 1  
        j = 0
        for file in validated_ai['path']:
            path = path_two + '/' + file
            #create_mfcc(path, alg)
            #plt.savefig(f'audio_img/ai_audio_img/ai_img_{j}')
            #plt.close()
            image = cv2.imread(f'audio_img/ai_audio_img/ai_img_{j}.png')
            image_cropped = remove_white_border(image) 
            pixel_array = np.array(image_cropped)
            data.append(pixel_array / 255)        
            j += 1
        combined_df = pd.concat([validated_df, validated_ai])
        labels = combined_df['label'].to_numpy()
        class_df = pd.DataFrame({'features': data, 'label': labels})
        class_df['label'] = label_encoder(class_df['label'])

        X = np.array(class_df["features"].tolist())
        y = np.array(class_df["label"].tolist())

        y_resampled = to_categorical(y)
        X_train, X_test, y_train, y_test = train_test_split(X, y_resampled, test_size=0.2, random_state=42)
        num_labels = len(class_df["label"].unique())

        two_d = Sequential()
        two_d.add(Conv2D(32, (3, 3), input_shape=(class_df["features"][0].shape)))
        two_d.add(Activation(activation='relu'))
        two_d.add(MaxPooling2D((2, 2)))
        two_d.add(Conv2D(64, (3, 3)))
        two_d.add(Activation(activation='relu'))
        two_d.add(MaxPooling2D((2, 2)))
        two_d.add(Conv2D(64, (3, 3)))
        two_d.add(Activation(activation='relu'))
        two_d.add(Flatten())
        two_d.add(Dense(num_labels))
        two_d.add(Activation(activation='softmax'))

        two_d.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
        two_d.summary()

        early = EarlyStopping(monitor="val_loss", patience=10)
        history = two_d.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, callbacks=[early])

        output_file = os.path.abspath('.') + '/results/2d_results.txt'
        test_loss, test_acc = two_d.evaluate(X_test, y_test)

        y_predict= two_d.predict(X_test)
        y_predict=np.argmax(y_predict, axis=1)
        y_actual=np.argmax(y_test, axis=1)
    
        create_cm(y_actual, y_predict)
        model_acc(history)
        model_loss(history)
        plot_roc_curve(y_actual, y_predict)

        with open(output_file, 'a') as output:
            output.write(f'Test Loss: {test_loss}\n')
            output.write(f'Test Accuracy: {test_acc}\n')
            output.write(f'AUC value: {roc_auc_score(y_actual, y_predict)}\n')
            output.write(f'F1-Score: {f1_score(y_actual, y_predict)}\n')
            output.write("-----------------------------------\n")
            output.close()   

        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_1.mp3', two_d, '2d', output_file) #HUMAN
        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_2.wav', two_d, '2d', output_file) #AI
        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_3.wav', two_d, '2d', output_file) #HUMAN
        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_4.wav', two_d, '2d', output_file) #AI
        detect_AI(os.path.abspath('.') + '/test_audio_clips/test_audio_5.wav', two_d, '2d', output_file) #AI

if __name__ == "__main__":
    main()