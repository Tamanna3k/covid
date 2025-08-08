import google.generativeai as genai


genai.configure(api_key="AIzaSyCK8IyrEfhr2ui3Snw9Mhuh0r0BLGq0hwU")


model = genai.GenerativeModel(model_name="gemini-1.5-flash")  # Use a valid model name


chat = model.start_chat(history=[])

print("Gemini Chatbot Started! Type 'exit' to quit.\n")

while True:
    prmt = input("You: ")
    if prmt.lower() == "exit":
        print("Chat ended.")
        break

    response = chat.send_message(prmt)
    print("Gemini:", response.text)
