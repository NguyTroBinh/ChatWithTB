import logging
from app.agent import RAGAgent
from app.config import OLLAMA_CHAT_MODEL

logging.basicConfig(level=logging.INFO)

tenant_id = "default"
user_id = "BinhNT"
session_id = "my-session"


def main():
    agent = RAGAgent()
    
    print("=" * 60)
    print(f"=== RAG Agent  | Model: {OLLAMA_CHAT_MODEL}")
    print(f"=== Tenant: {tenant_id}  |  User: {user_id}  |  Session: {session_id}")
    print("=" * 60)

    while True:
        query = input("Bạn: ").strip()
        if not query or query.lower() in ("/quit", "/exit", "/end"):
            print("Bye Bye!")
            break
        answer = agent.ask(query, tenant_id, user_id, session_id)
        print(f"Agent: {answer}\n")

if __name__ == "__main__":
    main()
