
import re

def clean_text(text):
    # Remove extra spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces at the beginning of each line
    text = re.sub(r" *\n *", "\n", text)

    # Remove multiple blank lines
    text = re.sub(r"\n+", "\n", text)

    # Remove spaces at the beginning and end
    text = text.strip()

    return text


if __name__ == "__main__":
    sample_text = """
    Employee     Leave Policy


    Employees
    should submit leave requests.
    """

    cleaned_text = clean_text(sample_text)

    print("Before cleaning:")
    print(sample_text)

    print("\nAfter cleaning:")
    print(cleaned_text)
