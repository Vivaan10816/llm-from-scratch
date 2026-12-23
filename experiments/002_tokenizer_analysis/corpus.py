TRAIN_ENGLISH = """
Artificial intelligence is transforming modern technology.
Machine learning algorithms identify patterns in large datasets.
Deep learning models learn hierarchical representations of information.
Natural language processing enables computers to understand human language.
Transformer architectures use attention mechanisms to process sequences.
Neural networks optimise their parameters through gradient descent.
Scientific research depends on careful observation and experimentation.
Physics describes the fundamental principles governing the universe.
Quantum mechanics studies the behaviour of matter at microscopic scales.
Mathematical models allow researchers to understand complex systems.
Software engineering involves designing reliable and maintainable systems.
Computer algorithms solve problems through systematic computational procedures.
Data structures organise information for efficient access and modification.
Language models predict sequences of tokens using learned representations.
Researchers evaluate models using quantitative and qualitative measurements.
"""

TRAIN_HINDI = """
कृत्रिम बुद्धिमत्ता आधुनिक तकनीक को बदल रही है।
मशीन लर्निंग बड़े डेटा में छिपे पैटर्न को पहचानती है।
वैज्ञानिक अनुसंधान में प्रयोग और अवलोकन का महत्वपूर्ण स्थान है।
भौतिक विज्ञान प्रकृति के मूलभूत नियमों का अध्ययन करता है।
गणित जटिल समस्याओं को समझने में सहायता करता है।
कंप्यूटर विज्ञान में एल्गोरिदम का महत्वपूर्ण योगदान है।
प्राकृतिक भाषा प्रसंस्करण मानव भाषा को समझने का प्रयास करता है।
शिक्षा और तकनीक समाज के विकास में महत्वपूर्ण भूमिका निभाती हैं।
"""

TRAIN_JAPANESE = """
人工知能は現代の技術を変革しています。
機械学習は大量のデータからパターンを学習します。
物理学は自然界の基本的な法則を研究します。
数学は複雑な問題を理解するために重要です。
科学研究には観察と実験が必要です。
自然言語処理は人間の言語を理解する技術です。
"""

TEST_ENGLISH = """
Researchers are developing intelligent systems for scientific discovery.
Attention mechanisms help language models understand relationships between words.
Efficient algorithms reduce computational costs and memory requirements.
Quantum computing may enable new approaches to mathematical problems.
Reliable software requires systematic testing and careful implementation.
"""

TEST_HINDI = """
वैज्ञानिक नई तकनीकों का उपयोग करके कठिन समस्याओं का समाधान खोज रहे हैं।
कृत्रिम बुद्धिमत्ता शिक्षा और चिकित्सा के क्षेत्र में उपयोगी हो सकती है।
गणित और भौतिक विज्ञान का अध्ययन हमारे ज्ञान को बढ़ाता है।
कंप्यूटर मानव भाषा को समझने के लिए विभिन्न एल्गोरिदम का उपयोग करते हैं।
"""

TEST_JAPANESE = """
研究者は新しい技術を開発しています。
人工知能は科学の発展に役立ちます。
効率的なアルゴリズムは計算時間を短縮します。
数学と物理学は自然を理解するために重要です。
"""

TEST_CODE_MIXED = """
आज मैंने एक नया machine learning model implement किया।
इस experiment में हमने tokenizer की performance evaluate की।
Python और C++ दोनों software engineering में उपयोगी हैं।
हमारा transformer model attention mechanism का उपयोग करता है।
Training complete होने के बाद validation loss analyse करेंगे।
"""

TRAIN_CORPUS = "\n".join(
    [
        TRAIN_ENGLISH,
        TRAIN_HINDI,
        TRAIN_JAPANESE,
    ]
)

EVALUATION_CORPORA = {
    "train": TRAIN_CORPUS,
    "english": TEST_ENGLISH,
    "hindi": TEST_HINDI,
    "japanese": TEST_JAPANESE,
    "code_mixed": TEST_CODE_MIXED,
    "multilingual": "\n".join(
        [
            TEST_ENGLISH,
            TEST_HINDI,
            TEST_JAPANESE,
            TEST_CODE_MIXED,
        ]
    ),
}


if __name__ == "__main__":
    print("Training corpus")
    print("Characters:", len(TRAIN_CORPUS))
    print("UTF-8 bytes:", len(TRAIN_CORPUS.encode("utf-8")))

    print("\nEvaluation corpora")

    for name, text in EVALUATION_CORPORA.items():
        print(
            f"{name:15s} | "
            f"Characters: {len(text):5d} | "
            f"Bytes: {len(text.encode('utf-8')):5d}"
        )
