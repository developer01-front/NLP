# ner_extraction.py

import spacy
import pandas as pd

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Sample dataset
documents = [
    "John Doe works at Google as a software engineer.",
    "Mary Smith is employed by Microsoft and lives in Seattle.",
    "Elon Musk is the CEO of SpaceX and Tesla.",
    "Jane Doe joined Amazon last year as a project manager."
]

# Extract all named entities
all_entities = []
for doc in documents:
    parsed_doc = nlp(doc)
    for ent in parsed_doc.ents:
        all_entities.append({
            "Text": ent.text,
            "Label": ent.label_,
            "Sentence": doc
        })

entities_df = pd.DataFrame(all_entities)
print("Named Entities:")
print(entities_df)

# Extract structured Person-Organization table
person_org = []
for doc in documents:
    parsed_doc = nlp(doc)
    persons = [ent.text for ent in parsed_doc.ents if ent.label_ == "PERSON"]
    orgs = [ent.text for ent in parsed_doc.ents if ent.label_ == "ORG"]
    for person in persons:
        person_org.append({
            "Person": person,
            "Organization": ", ".join(orgs),
            "Sentence": doc
        })

person_org_df = pd.DataFrame(person_org)
print("\nStructured Person-Organization Table:")
print(person_org_df)
