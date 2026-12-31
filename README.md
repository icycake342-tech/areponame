# areponame
it fine tunes a model to your discord package and lets you chat with it
first request your package zip (User Settings > Data & Privacy > Request all of my Data)
then either upload it to your computer if you have a good gpu, or go to google colab > make new notebook > set runtime type > T4 GPU
upload the discord package zip file and make sure it is named (package.zip)
then install the dependencies: !pip install -r requirements.txt
then run the scripts in order:
1. prepare_data.py
2. train _clone.py
3. chat.py
