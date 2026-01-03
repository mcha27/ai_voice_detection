HOW TO USE THE PROGRAM

There are two algorithms: "nn" or "2d". Type "nn" or "2d" into the second argument in the command line.

For example, if I wanted to run the 2D CNN algorithm, I would type:

python3 detection.py 2d
(NOTE: You have to be in the "code" directory)

All audio data is present in the audio_recordings folder

The MFCCs are already provided for you in the audio_img folder. If you want to recreate them, uncomment lines 211-213 and 223-225 in the detection.py file.

NOTE: sometimes, if there are too many processes going on or not enough memory space available, the program will be killed. Just close and reload the window and it should be fixed.

The expected output goes as follows: depending on which algorithm you use, you can expect a TXT file with results in the /code/results/ directory. Also, graphs should pop-up towards the end of the program.