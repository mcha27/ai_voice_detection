import pandas as pd
import os
import shutil

validated_path = 'validated.tsv'
df = pd.read_csv(validated_path, sep='\t')
directory = os.path.abspath('..') + '/' + 'common_voice/cv-corpus-18.0-delta-2024-06-14/en/clips'
new_dir = os.path.abspath('..') + '/' + 'common_voice/clips_human'
print(directory)
print(new_dir)


for file_name in df['path']:
    source_file = os.path.join(directory, file_name)
    destination_file = os.path.join(new_dir, file_name)

    if os.path.exists(source_file):
        shutil.copy(source_file, destination_file)
        print(f"Copied {file_name} to {new_dir}")
    else:
        print(f"File {file_name} does not exist in the source directory.")


