from utils import build_knowledge_base, best_answer, save_correction

def main():
    faq_df, corr_map = build_knowledge_base()
    print("🤖 HITL Insurance/Healthcare Assistant (type 'exit' to quit)\n")
    while True:
        user = input("👤 You: ").strip()
        if user.lower() == "exit":
            print("Bye!")
            break

        ans, source = best_answer(user, faq_df, corr_map)
        print(f"🤖 AI ({source}): {ans}")

        fb = input("Is this correct? (y/n): ").strip().lower()
        if fb == "y":
            append_log(user, ans, True, None)
            print("✅ Logged as correct.\n")
        else:
            corr = input("Please provide the correct response: ").strip()
            if corr:
                save_correction(user, corr)
                print("✅ Correction saved. It will be used next time.\n")
            else:
                print("⚠️ Marked incorrect, but no correction provided.\n")

        # Reload KB so new corrections are applied immediately in next turn
        faq_df, corr_map = build_knowledge_base()

if __name__ == "__main__":
    main()
