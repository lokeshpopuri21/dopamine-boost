import pandas as pd
import random
from faker import Faker
import os

fake = Faker()

# Setup values
moods = ['Anxious', 'Tired', 'Neutral', 'Sad', 'Happy', 'Excited', 'Calm', 'Angry', 'Bored', 'Frustrated']
activities = ['Studying', 'Working', 'Relaxing', 'Exercising', 'Commuting', 'Meditating', 'Gaming']
times = ['Morning', 'Late Morning', 'Afternoon', 'Evening', 'Night', 'Late Night']
environments = ['Quiet', 'Noisy', 'Outdoors', 'Indoors', 'Natural', 'Office', 'Café']
genres = ['Classical', 'Lo-fi', 'EDM', 'Pop', 'Rock', 'Instrumental', 'Jazz', 'Ambient', 'Hip-hop']
modes = ['Major', 'Minor', 'Mixolydian', 'Dorian']
playlists = ['Focus', 'Relaxation', 'Sleep', 'Motivation', 'Workout', 'Mindfulness']
replay_choices = ['Replay', 'Skipped']
mood_after_options = {
    'positive': ['Focused', 'Motivated', 'Energized', 'Happy', 'Inspired'],
    'neutral': ['Calm', 'Neutral', 'Balanced'],
    'negative': ['Sleepy', 'Tired', 'Low', 'Sad', 'Drained']
}

# Generator function
def generate_record(user_id, category):
    mood_after = random.choice(mood_after_options[category])
    return {
        'User_ID': user_id,
        'Age': random.randint(18, 45),
        'Mood_Before': random.choice(moods),
        'Energy_Level_Before': random.randint(1, 10),
        'Stress_Level': random.randint(1, 10),
        'Focus_Level_Before': random.randint(1, 10),
        'Activity_Type': random.choice(activities),
        'Time_Of_Day': random.choice(times),
        'Environment': random.choice(environments),
        'Music_Genre': random.choice(genres),
        'Tempo_BPM': random.randint(60, 180),
        'Music_Mode': random.choice(modes),
        'Playlist_Type': random.choice(playlists),
        'Duration_Listened': round(random.uniform(3.0, 120.0), 2),
        'Replay_or_Skipped': random.choice(replay_choices),
        'Mood_After': mood_after,
        'Energy_Level_After': random.randint(1, 10),
        'Focus_Level_After': random.randint(1, 10),
        'Rating': random.randint(1, 5),
        'category': category
    }

# Data generation
data = []
user_id = 1
samples_per_class = 200
for category in ['positive', 'neutral', 'negative']:
    for _ in range(samples_per_class):
        data.append(generate_record(user_id, category))
        user_id += 1

df = pd.DataFrame(data)

# Ensure directory exists
save_path = 'C:/Users/popur/OneDrive/Desktop/dopamine_music_prediction/data'
os.makedirs(save_path, exist_ok=True)

# Save to CSV
csv_path = os.path.join(save_path, 'balanced_dopamine_dataset_600.csv')
df.to_csv(csv_path, index=False)

print(f"✅ Dataset saved successfully at {csv_path}")
