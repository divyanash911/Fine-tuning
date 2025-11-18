import json
import random

# --- Source Data for Generation ---
# Prompts are organized by category for better readability and management.
entry_data_by_category = {
    "Travel": [
        {"prompt": "Book a flight to Springfield", "clarifications": [
            "Which Springfield are you referring to (e.g., Illinois, Massachusetts)?",
            "For what date do you want to book the flight?",
            "How many passengers will be traveling?"
        ]},
        {"prompt": "Reserve a hotel room in Paris", "clarifications": [
            "Which hotel or area do you prefer in Paris?",
            "What are the check-in and check-out dates?",
            "What type of room would you like (e.g., single, double)?"
        ]},
        {"prompt": "Plan a road trip this weekend", "clarifications": [
            "What destinations are you considering for the trip?",
            "What's your budget for the trip?",
            "Are you looking for the shortest route or a scenic one?"
        ]}
    ],
    "Technology": [
        {"prompt": "Install the latest software update", "clarifications": [
            "Which device needs to be updated (phone, laptop, etc.)?",
            "Do you want to back up your data before starting the update?",
            "Are you connected to a stable Wi-Fi network?"
        ]},
        {"prompt": "Reset my account password", "clarifications": [
            "Which account do you need to reset (e.g., email, social media)?",
            "Should I send the reset link to your email or phone number?",
            "Is this for a personal or a work-related account?"
        ]},
        {"prompt": "Set up a new Wi-Fi network", "clarifications": [
            "What would you like to name the new network (SSID)?",
            "What password would you like to set for it?",
            "Should the network be visible or hidden?"
        ]}
    ],
    "Science": [
        {"prompt": "Explain quantum mechanics", "clarifications": [
            "Would you prefer a simple analogy or a more technical explanation?",
            "Should the explanation focus on a specific concept, like superposition or entanglement?",
            "Do you want to include the historical context?"
        ]},
        {"prompt": "What is climate change?", "clarifications": [
            "Are you interested in the causes, effects, or potential solutions?",
            "Should I focus on the global impact or a specific region?",
            "Do you want recent scientific data or a general summary?"
        ]},
        {"prompt": "Describe the process of photosynthesis", "clarifications": [
            "Do you need a basic overview or a detailed chemical breakdown?",
            "Should I include a diagram to illustrate the process?",
            "Are you interested in how different environmental factors affect it?"
        ]}
    ],
    "History & Politics": [
        {"prompt": "Tell me about World War II", "clarifications": [
            "Which aspect are you interested in: the European theater, the Pacific theater, or the home front?",
            "Are you looking for a timeline of key events or the causes and consequences?",
            "Should I focus on military strategies or the human impact?"
        ]},
        {"prompt": "Who was Alexander the Great?", "clarifications": [
            "Are you interested in his military campaigns, his personal life, or his legacy?",
            "Do you want historical facts or the legends surrounding him?",
            "Would you like a brief overview or a detailed biography?"
        ]},
        {"prompt": "Explain the U.S. Constitution", "clarifications": [
            "Do you want a summary of the original articles or the amendments?",
            "Are you focusing on a specific concept, like the separation of powers?",
            "Is this for academic research or general knowledge?"
        ]}
    ],
    "Health": [
        {"prompt": "Schedule a doctor's appointment", "clarifications": [
            "With which doctor or specialty (e.g., general, dentist)?",
            "Do you prefer an in-person or a telehealth consultation?",
            "What days and times work best for you?"
        ]},
        {"prompt": "Set a reminder for my medication", "clarifications": [
            "What is the name of the medication?",
            "How often should I remind you (e.g., daily, twice a day)?",
            "At what specific time(s) should the reminder be set?"
        ]}
    ],
    "Entertainment & Leisure": [
        {"prompt": "Pick a movie for tonight", "clarifications": [
            "What genre are you in the mood for (e.g., comedy, thriller)?",
            "Are you looking for a new release or a classic film?",
            "Which streaming service should I search on?"
        ]},
        {"prompt": "Recommend a book", "clarifications": [
            "Which genre do you enjoy (e.g., fantasy, mystery, non-fiction)?",
            "Do you have a favorite author I can use as a reference?",
            "Are you looking for a standalone novel or the start of a series?"
        ]},
        {"prompt": "Choose a music playlist", "clarifications": [
            "What's the occasion (e.g., workout, focus, relaxing)?",
            "Do you prefer a specific genre or a mix?",
            "Should the playlist feature new artists or popular hits?"
        ]}
    ],
    "Education": [
        {"prompt": "Schedule an online class", "clarifications": [
            "What is the subject or course for the class?",
            "What is the preferred date and time?",
            "Is this for a one-on-one session or a group class?"
        ]},
        {"prompt": "Submit my assignment", "clarifications": [
            "For which course is this assignment?",
            "Is there a specific file format required for the submission?",
            "Can you confirm the submission deadline?"
        ]}
    ],
    "Finance": [
        {"prompt": "Invest my money", "clarifications": [
            "What is your risk tolerance (low, medium, high)?",
            "Are you investing for a long-term or short-term goal?",
            "Are you interested in stocks, bonds, or mutual funds?"
        ]},
        {"prompt": "Check my account balance", "clarifications": [
            "Which account would you like to check (e.g., checking, savings)?",
            "Do you want the current balance or a summary of recent transactions?",
            "Would you like to see balances for all your accounts?"
        ]}
    ],
    "E-commerce & Shopping": [
        {"prompt": "Buy a gift", "clarifications": [
            "Who is the gift for and what is the occasion?",
            "What is your budget for the gift?",
            "Do you have any specific categories in mind, like electronics or books?"
        ]},
        {"prompt": "Track my package", "clarifications": [
            "Which order are you referring to?",
            "Could you please provide the tracking number?",
            "Do you want to know the current status or the estimated delivery date?"
        ]}
    ]
}

# --- Dataset Generation ---

# Flatten the structured data into a single list for random sampling
all_entries = [item for category in entry_data_by_category.values() for item in category]

# Configuration for the dataset size and output filename
num_samples = 20000
language_tag = "english"
output_filename = f"clarification_questions_{num_samples // 1000}k_{language_tag}_diverse.jsonl"

# The list to hold the generated dataset entries
dataset = []

# Loop to generate the specified number of samples
for _ in range(num_samples):
    # Randomly select a prompt and one of its clarifications
    entry = random.choice(all_entries)
    prompt = entry["prompt"]
    clarification = random.choice(entry["clarifications"])
    
    # Append the structured data to our dataset list
    dataset.append({
        "prompt": prompt,
        "clarification": clarification,
        "language": language_tag.capitalize() # e.g., "English"
    })

# Save the generated dataset to a JSONL file
with open(output_filename, "w", encoding="utf-8") as f:
    for item in dataset:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"✅ Dataset generation complete.")
print(f"   - Samples created: {len(dataset)}")
print(f"   - File saved as: {output_filename}")