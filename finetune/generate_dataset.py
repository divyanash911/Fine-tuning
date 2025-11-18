import csv
import json
import random

def generate_clarification_dataset(num_samples_per_lang=10000):
    """
    Generates a multilingual dataset of ambiguous prompts and their
    clarification questions for English and Hindi.
    """
    language_data = {
        'en': {
            'name': 'English',
            'ambiguous_cities': ["Springfield", "Paris", "London", "Cambridge", "Portland", "Alexandria", "Georgetown", "Oxford", "Manchester"],
            'travel_actions': ["Book a flight to", "Find a hotel in", "Get directions to", "What's the weather in", "Show me restaurants in"],
            'ambiguous_nouns': {
                "bank": ["the financial institution", "the side of a river"],
                "bat": ["the flying mammal", "a piece of sporting equipment"],
                "crane": ["the bird", "a construction machine"],
                "java": ["the coffee", "the programming language"],
                "rock": ["a genre of music", "a stone"],
                "ring": ["a piece of jewelry", "the sound a phone makes"],
                "watch": ["a timepiece", "the act of observing something"]
            },
            'broad_topics': ["history", "science", "art", "cars", "computers", "food", "music", "animals"],
            'broad_actions': ["Tell me about", "Explain", "I want to learn about", "Find information on"],
            'vague_requests': {
                "pizza": ["Do you want to order a pizza, find a recipe, or look for nearby restaurants?", "Are you looking for delivery, takeout, or a recipe?"],
                "weather": ["For which location?", "Do you want the current forecast, a weekly outlook, or weather alerts?"],
                "news": ["What topics are you interested in (e.g., world news, tech, sports)?", "Are you looking for today's headlines or news about a specific subject?"],
                "timer": ["For how long should I set the timer?", "What should I name this timer?"]
            },
            'common_products': ["the new iPhone", "the latest Galaxy phone", "the new MacBook"],
            'common_names': ["John Smith", "Maria Garcia", "James Johnson", "David Miller"],
            'personal_actions': {
                "Call mom": "I don't have access to your contacts. What is her number?",
                "Remind me to take my medicine": "What is the name of the medicine and at what time should I remind you?",
                "Cancel my appointment": "Which appointment would you like to cancel? I'll need to know the date and time.",
                "Where is my package?": "To track your package, please provide the tracking number or the name of the retailer."
            }
        },
        'hi': {
            'name': 'Hindi',
            'ambiguous_cities': ["औरंगाबाद", "प्रतापगढ़", "रामपुर", "बिलासपुर", "हमीरपुर", "दिल्ली", "पटना", "जयपुर"],
            'travel_actions': ["के लिए फ़्लाइट बुक करें", "में एक होटल खोजें", "के लिए दिशा-निर्देश प्राप्त करें", "का मौसम कैसा है", "में रेस्टोरेंट दिखाएं"],
            'ambiguous_nouns': {
                "आम": ["फल", "साधारण या सामान्य"],
                "उत्तर": ["एक दिशा", "किसी प्रश्न का जवाब"],
                "सोना": ["एक कीमती धातु", "नींद की क्रिया"],
                "हार": ["पराजय", "गले में पहनने वाला आभूषण"],
                "कल": ["बीता हुआ दिन", "आने वाला दिन"],
                "जल": ["पीने वाला पानी", "किसी चीज़ का जलना"],
                "पर": ["पंख", "संयोजक (लेकिन)"]
            },
            'broad_topics': ["इतिहास", "विज्ञान", "कला", "गाड़ियाँ", "कंप्यूटर", "भोजन", "संगीत", "जानवर"],
            'broad_actions': ["के बारे में बताएं", "समझाएं", "के बारे में सीखना है", "पर जानकारी खोजें"],
            'vague_requests': {
                "पिज्जा": ["क्या आप पिज्जा ऑर्डर करना चाहते हैं, रेसिपी खोजना चाहते हैं, या आस-पास के रेस्टोरेंट ढूंढना चाहते हैं?", "क्या आप डिलीवरी, टेकआउट या रेसिपी ढूंढ रहे हैं?"],
                "मौसम": ["किस स्थान के लिए?", "क्या आप वर्तमान पूर्वानुमान, साप्ताहिक दृष्टिकोण, या मौसम अलर्ट चाहते हैं?"],
                "समाचार": ["आप किन विषयों में रुचि रखते हैं (जैसे, विश्व समाचार, तकनीक, खेल)?", "क्या आप आज की सुर्खियाँ या किसी विशिष्ट विषय के बारे में समाचार खोज रहे हैं?"],
                "टाइमर": ["मुझे कितनी देर के लिए टाइमर सेट करना चाहिए?", "मैं इस टाइमर को क्या नाम दूं?"]
            },
            'common_products': ["नया आईफोन", "लेटेस्ट गैलेक्सी फोन", "नया मैकबुक"],
            'common_names': ["राहुल शर्मा", "पूजा कुमारी", "अमित पटेल", "सुनीता देवी", "राजेश कुमार"],
            'personal_actions': {
                "माँ को कॉल करो": "मेरे पास आपके संपर्क (contacts) नहीं हैं। उनका नंबर क्या है?",
                "दवा लेने की याद दिलाओ": "दवा का नाम क्या है और मुझे आपको किस समय याद दिलाना चाहिए?",
                "मेरी अपॉइंटमेंट रद्द करो": "आप कौन सी अपॉइंटमेंट रद्द करना चाहेंगे? मुझे तारीख और समय जानना होगा।"
            }
        }
    }

    # --- Universal Generator Functions ---

    def _generate_geographic(lang):
        data = language_data[lang]
        city = random.choice(data['ambiguous_cities'])
        prompt = f"{random.choice(data['travel_actions'])} {city}।" if lang == 'hi' else f"{random.choice(data['travel_actions'])} {city}."
        clarification_text = {"en": "Which {} are you referring to? Could you please specify a state or country?", "hi": "आप किस {} की बात कर रहे हैं? क्या आप कृपया राज्य या देश निर्दिष्ट कर सकते हैं?"}
        return prompt, clarification_text[lang].format(city)

    def _generate_lexical(lang):
        data = language_data[lang]
        word, meanings = random.choice(list(data['ambiguous_nouns'].items()))
        options = " या ".join(meanings) if lang == 'hi' else " or ".join(meanings)
        prompt_text = {"en": "What is a {}?", "hi": "{} क्या है?"}
        clarification_text = {"en": "Are you asking about {}?", "hi": "क्या आप {} के बारे में पूछ रहे हैं?"}
        return prompt_text[lang].format(word), clarification_text[lang].format(options)

    def _generate_scope(lang):
        data = language_data[lang]
        topic = random.choice(data['broad_topics'])
        prompt = f"{random.choice(data['broad_actions'])} {topic}।" if lang == 'hi' else f"{random.choice(data['broad_actions'])} {topic}."
        clarification_text = {"en": "Can you be more specific? Are you interested in a particular aspect or era of {}?", "hi": "क्या आप और विशिष्ट हो सकते हैं? क्या आप {} के किसी विशेष पहलू या युग में रुचि रखते हैं?"}
        return prompt, clarification_text[lang].format(topic)

    def _generate_action_intent(lang):
        data = language_data[lang]
        topic, clarifications = random.choice(list(data['vague_requests'].items()))
        return f"{topic.capitalize()}", random.choice(clarifications)

    def _generate_entity(lang):
        data = language_data[lang]
        if random.random() > 0.5:
            entity = random.choice(data['common_products'])
            prompt_text = {"en": "Tell me about {}", "hi": "मुझे {} के बारे में बताएं"}
            clarification_text = {"en": "Which specific model or version of {} are you interested in?", "hi": "आप {} के किस विशिष्ट मॉडल या संस्करण में रुचि रखते हैं?"}
        else:
            entity = random.choice(data['common_names'])
            prompt_text = {"en": "Find information about {}", "hi": "{} के बारे में जानकारी ढूंढें"}
            clarification_text = {"en": "There are many people with that name. Do you have any more details, like a profession or location?", "hi": "इस नाम के बहुत से लोग हैं। क्या आपके पास कोई और विवरण है, जैसे पेशा या स्थान?"}
        return prompt_text[lang].format(entity), clarification_text[lang].format(entity)

    def _generate_personal(lang):
        data = language_data[lang]
        return random.choice(list(data['personal_actions'].items()))
    full_dataset = []
    for lang_code in ['en', 'hi']:
        generation_functions = [
            (_generate_geographic, 0.15), (_generate_lexical, 0.20),
            (_generate_scope, 0.25), (_generate_action_intent, 0.20),
            (_generate_entity, 0.15), (_generate_personal, 0.05)
        ]
        functions, weights = zip(*generation_functions)
        
        for _ in range(num_samples_per_lang):
            chosen_func = random.choices(functions, weights=weights, k=1)[0]
            prompt, clarification = chosen_func(lang_code)
            full_dataset.append({"prompt": prompt, "clarification": clarification})

    return full_dataset

# --- Execution ---
if __name__ == "__main__":
    # Generate 10k samples for each language, resulting in 20k total
    final_dataset = generate_clarification_dataset(num_samples_per_lang=10000)
    
    # Shuffle the combined dataset
    random.shuffle(final_dataset)
    
    # --- Save to a CSV file ---
    file_path = "clarification_queries_20k.csv"
    
    # Using 'utf-8' encoding is crucial for handling Hindi characters
    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Write the header
        writer.writerow(['input', 'output'])
        # Write the data rows
        for item in final_dataset:
            writer.writerow([item['prompt'], item['clarification']])

    print(f"✅ Successfully generated dataset with {len(final_dataset)} samples.")
    print(f"💾 Saved to CSV file: {file_path}")