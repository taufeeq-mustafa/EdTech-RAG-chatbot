from generator.generator import RetrieverGenerator

def main():
    rg = RetrieverGenerator()
    while True:
        question = input("\nEnter your question (or 'exit' to quit): ")
        if question.lower() == "exit":
            break

        answer = rg.answer(question)
        print("\nAnswer:\n", answer)

if __name__ == "__main__":
    main()
