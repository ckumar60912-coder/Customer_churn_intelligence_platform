
import os
import json

def answer_question(question, context):
    """
    Uses OpenAI only when OPENAI_API_KEY is configured.
    Otherwise provides a safe local helper for common ML/churn questions.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            instructions = (
                "You are a careful data-science tutor inside a customer churn analytics app. "
                "Answer in clear, beginner-friendly language. Use only the supplied dashboard "
                "context for claims about this dataset. If the context does not contain an answer, "
                "say so. Do not claim churn probability proves what a customer will do."
            )
            response = client.responses.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                instructions=instructions,
                input="Dashboard context:\n" + json.dumps(context, default=str) +
                      "\n\nUser question:\n" + question
            )
            return response.output_text
        except Exception as exc:
            return ("The AI API could not be reached. Check your API key, model access, and network. "
                    f"Technical detail: {exc}")

    q = question.lower()
    if "recall" in q:
        return ("Recall batata hai ki actual churned customers mein se model ne kitne correctly identify kiye. "
                "Churn use-case mein low recall ka matlab kuch at-risk customers miss ho sakte hain.")
    if "precision" in q:
        return ("Precision batata hai ki model ne jin customers ko churn-risk kaha, unmein se kitne actually churned the.")
    if "f1" in q:
        return "F1-score precision aur recall ka harmonic mean hai. Ye dono ko ek combined score mein summarize karta hai."
    if "roc" in q or "auc" in q:
        return "ROC-AUC model ki ability measure karta hai ki churned aur retained customers ko kitna achha rank karta hai. Higher is generally better."
    if "shap" in q:
        return "SHAP feature contributions estimate karta hai: kaun-se input features model output ko upar ya neeche push kar rahe hain. Ye causation prove nahi karta."
    if "probability" in q or "risk" in q:
        return "Churn probability model ka estimated score hai, guarantee nahi. Is starter app mein <40% Low, 40–69.9% Medium, aur 70%+ High risk labels use hote hain; business validation ke baad thresholds tune karein."
    if "model" in q and context.get("model_metrics"):
        return "Model comparison metrics available hain. Overview ya Model Performance page par Accuracy, Precision, Recall, F1 aur ROC-AUC compare karein."
    return ("Main local helper mode mein hoon. Precision, recall, F1-score, ROC-AUC, SHAP, "
            "churn probability ya model comparison ke baare mein pooch sakte hain. "
            "Generative answers enable karne ke liye .env mein OPENAI_API_KEY configure karein.")
