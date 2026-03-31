import tkinter as tk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ================= DATA =================
articles = [
    "To reset your password, go to settings and click reset password.",
    "To update payment method, go to billing section.",
    "Check your router and restart it for internet issues.",
    "To request a refund, go to orders and click refund."
]

labels = ["Account", "Billing", "Technical", "Refund"]

# ================= MODEL =================
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(articles)

model = MultinomialNB()
model.fit(X, labels)

# ================= CHAT FUNCTION =================
def send_message():
    user_text = entry.get().strip()
    if not user_text:
        return

    # Display user message
    chat_box.config(state="normal")
    chat_box.insert(tk.END, "You: " + user_text + "\n")

    # Predict
    q_vec = vectorizer.transform([user_text])
    pred = model.predict(q_vec)[0]

    # Get all matching articles
    responses = [a for a, l in zip(articles, labels) if l == pred]

    # Display bot response
    chat_box.insert(tk.END, f"Bot ({pred}):\n")
    for res in responses:
        chat_box.insert(tk.END, "• " + res + "\n")

    chat_box.insert(tk.END, "\n")
    chat_box.config(state="disabled")
    chat_box.yview(tk.END)

    entry.delete(0, tk.END)

# ================= GUI =================
root = tk.Tk()
root.title("💬 AI Help Desk Chatbot")
root.geometry("500x450")
root.configure(bg="#1e1e2f")

# Title
tk.Label(root, text="💬 AI Help Desk Chatbot",
         font=("Arial", 16, "bold"),
         bg="#1e1e2f", fg="white").pack(pady=10)

# Chat box
chat_box = tk.Text(root, height=18, width=55,
                   bg="#2c2c3e", fg="white",
                   font=("Arial", 10))
chat_box.pack(pady=10)
chat_box.config(state="disabled")

# Input frame
frame = tk.Frame(root, bg="#1e1e2f")
frame.pack()

entry = tk.Entry(frame, width=35)
entry.grid(row=0, column=0, padx=5)

send_btn = tk.Button(frame, text="Send",
                     command=send_message,
                     bg="#4CAF50", fg="white")
send_btn.grid(row=0, column=1)

# Run
root.mainloop()
