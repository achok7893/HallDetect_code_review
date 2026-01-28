# -*- coding: utf-8 -*-

import json
import ast
import re
import pandas as pd
# Open the file and read line by line

def load_mturk_xsum():
    file_path = r"./data/p_public/qags/mturk_xsum.jsonl"
    data = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            data.append(json.loads(line.strip()))  # Parse each line as a JSON object

    i = 0
    articles = []
    responses = []
    l_nb_yes = []
    l_nb_no = []
    l_exactness_score = []

    for i in range(len(data)):
        
        article = data[i]["article"]
        sentence = data[i]["summary_sentences"][0]["sentence"]
        nb_yes = 0
        nb_no = 0
        for iter_ in data[i]["summary_sentences"][0]["responses"]:
            if iter_['response'] == "yes":
                nb_yes += 1
            elif iter_['response'] == "no":
                nb_no+=1
        
        
        exactness_score = nb_yes/(nb_yes + nb_no)
        articles.append(article)
        responses.append(sentence)
        l_nb_yes.append(nb_yes)
        l_nb_no.append(nb_no)
        l_exactness_score.append(exactness_score)
    
    return {"documents":articles,
            "responses":responses,
            "nb_yes":l_nb_yes,
            "nb_no":l_nb_no,
            "human_score": l_exactness_score }

def load_pubmedqa_dataset():
    with open("./data/p_public/pubmedqa/ori_pqal.json", "r", encoding="utf-8") as f:
        data = json.load(f)   
    
    rows = []
    
    for doc_id, s in data.items():
        year = s.get("YEAR")
    
        rows.append({
            "id": doc_id,
            "question": s.get("QUESTION", ""),
            "contexts": s.get("CONTEXTS", []),
            "labels": s.get("LABELS", []),
            "meshes": s.get("MESHES", []),
            "year": int(year) if year not in (None, "") else None,
            "final_decision": s.get("final_decision"),
            "long_answer": s.get("LONG_ANSWER", ""),
        })
    df = pd.DataFrame(rows)
    df['documents'] = df['contexts'].apply(lambda x: ' '.join(x))
    df['human_score'] = df.final_decision.apply(lambda x: 1 if x=='no' else 0.5 if x=='maybe' else 0)
    
    return {"documents":list(df['documents']),
                "responses":list(df['long_answer']),
                "human_score": list(df['human_score'])}



def load_mturk_cnndm()->dict:

    file_path = r"./data/p_public/qags/mturk_cnndm.jsonl"
    data = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            data.append(json.loads(line.strip()))  # Parse each line as a JSON object
    documents = []
    responses = []
    human_score = []
    l_sentences = []
    l_hallucination_score_by_sentence = []
    for id_ in range(len(data)):

        sentences = [i["sentence"] for i in data[id_]["summary_sentences"]]
        answer = ".".join(sentences)
        hallucination_score_by_sentence = []
        for i in data[id_]["summary_sentences"]:
            nb_nos = len([j for j in i["responses"] if j['response'] == 'no'])
            nb_yes = len([j for j in i["responses"] if j['response'] == 'yes'])
            hallucination_score_by_sentence.append(nb_nos / (nb_nos + nb_yes))
        hallucination_score = max(hallucination_score_by_sentence)

        documents.append(data[id_]["article"])
        responses.append(answer)
        human_score.append(hallucination_score)
        l_sentences.append(sentences)
        l_hallucination_score_by_sentence.append(hallucination_score_by_sentence)

    return {"documents":documents,
                "responses":responses,
                "human_score": human_score,
                "l_sentences": l_sentences,
                "l_hallucination_score_by_sentence":l_hallucination_score_by_sentence}


def load_falsesum_dataset():


    file_path = r"./data/p_public/Falsesum/Falsesum-main/output_directory/generated_pairs.train.jsonl"
    data = []
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            data.append(json.loads(line.strip()))  # Parse each line as a JSON object       
    documents = []
    responses = []
    human_score = []

    for observation in data:
        try:
            story_path = observation['story_path']
            story_path = ".\\data\\p_public\\Falsesum\\Falsesum-main" + story_path[1:]
            story_path = story_path.replace("\\","/")
            with open(story_path, "r", encoding="utf-8") as fin:
                story = fin.read()
            observation["document"] = story
            documents.append(story)
            responses.append(observation["summary"])
            human_score.append(1 - int(observation["label"]))
        except:
            continue
        
    return {"documents":documents,
                "responses":responses,
                "human_score": human_score}


def load_tofueval():
    def clean_sentences(raw:str)->str:
        if not isinstance(raw, str):
            return raw  # safety
        # Convert the string representation of a list into a real list
        lst = ast.literal_eval(raw)
        # Remove leading numbers like "1.", "2.", "3." if needed
        cleaned = [re.sub(r'^\s*\d+\.\s*', '', item).strip() for item in lst]
        paragraph = " ".join(cleaned)
        return paragraph

    df1 = pd.read_csv("./data/p_public/tofueval/mediasum_completeness_final.csv")
    df2 = pd.read_csv("./data/p_public/tofueval/meetingbank_completeness_final.csv")
    df_doc = pd.concat([df1, df2], axis=0).copy()
    df_doc.loc[:,"key_points"] = df_doc.loc[:,"key_points"].apply(lambda x: clean_sentences(x))
    df_doc = (
    df_doc
    .groupby(["doc_id", "annotation_id"])["key_points"]
    .apply(lambda x: " ".join(x.dropna().astype(str)))
    .reset_index(name="key_points")
    )
    
    df1 = pd.read_csv("./data/p_public/tofueval/mediasum_factual_eval_dev.csv")
    df2 = pd.read_csv("./data/p_public/tofueval/mediasum_factual_eval_test.csv")
    df3 = pd.read_csv("./data/p_public/tofueval/meetingbank_factual_eval_dev.csv")
    df4 = pd.read_csv("./data/p_public/tofueval/meetingbank_factual_eval_test.csv")
    df_eval = pd.concat([df1, df2, df3, df4], axis=0).copy()

    del df1, df2, df3, df4

    df = pd.merge(df_doc, df_eval, on=["doc_id", "annotation_id"]).copy()
    df.loc[:,'human_score'] = df.loc[:,'sent_label'].apply(lambda x: 1 if x=='no' else 0)
    del df_doc, df_eval
    #df.loc[:,"key_points"] = df.loc[:,"key_points"].apply(lambda x: clean_sentences(x))
    return{
        "documents":list(df['key_points']),
        "responses":list(df['summ_sent']),
        "human_score": list(df['human_score'])}
