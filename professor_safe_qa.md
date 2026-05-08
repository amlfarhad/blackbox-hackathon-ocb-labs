# OCB Labs - Honest Professor Q&A

## 1. What exactly did you build?

We built a lightweight hybrid prediction pipeline for estimating how a person would answer unseen questions.

It was not one end-to-end trained model.

It had three main parts:
- a survey-grounded backbone
- an LLM-assisted question interpretation layer
- a statistical reranking / closer layer

## 2. Was this a pure machine learning model?

No.

It was a mix of:
- direct survey signals
- hand-engineered features
- GPT-assisted feature and question reasoning
- classical ML / reranking

So the honest answer is that it was a hybrid system, not a single clean ML model.

## 3. Was this a pure LLM system?

Also no.

GPT-5.4 through Codex helped with the language-reasoning side, but it was not simply generating all final answers directly.

The backbone still came from survey data and structured scoring.

## 4. What do you mean by the survey-grounded backbone?

We used the survey CSVs to build a structured representation of each respondent.

Some parts were taken directly from the surveys, like demographics and political responses.

Other parts were broader summary signals built from related survey responses.

That gave us a stable person-level profile to start from.

## 5. How did you decide which survey responses were related?

There were two cases.

First, some groups were already defined by the survey itself, like standard multi-item scales.

Second, some broader custom features were our own modeling choice.

For those, GPT-5.4 through Codex helped reason about which signals seemed conceptually related and worth combining, and then we encoded those choices explicitly in code.

So yes, some of the feature engineering was LLM-assisted.

## 6. So what exactly was GPT doing?

GPT-5.4 through Codex mainly helped in two places:

- deciding how to interpret unseen question wording
- helping us design or refine broader feature groupings and weak-block fixes

So it was more of a semantic reasoning and system-design assistant than a raw answer generator.

## 7. Why did you use Codex chat instead of API calls?

Mainly for hackathon speed.

Using Codex chat made it much faster to iterate on:
- question interpretation
- semantic mappings
- weak-block debugging
- feature ideas

It reduced engineering overhead compared to repeatedly wiring API loops during the hackathon.

## 8. How did the system use the person profile?

For each unseen question, the system tried to decide which parts of the person profile were relevant.

Then it scored the possible answers for that person.

So instead of reacting only to the wording of the question, it was trying to match question demands to respondent tendencies.

## 9. What does the question interpretation layer mean?

It means the system tried to understand what a new question was actually measuring.

For example:
- background
- politics
- source trust
- sharing behavior

That interpretation helped decide which person signals should matter most for that question.

## 10. What was the statistical layer doing?

The statistical layer acted more like a closer.

It helped stabilize predictions and rerank weak question groups without rewriting everything.

This was important because broad global changes usually hurt more than they helped.

## 11. What worked best?

Three things mattered most:

- strong survey-based person grounding
- better anchoring on background and political questions
- targeted reranking on weak groups like article-sharing behavior and source-trust questions

The best gains came from selective fixes, not from making the whole pipeline bigger.

## 12. What did not work?

Broad blending across the whole system usually hurt.

Overly aggressive semantic changes often sounded reasonable but damaged correlation.

The system worked best when we kept the strong backbone stable and only intervened on weak blocks.

## 13. Why do you call it lightweight?

Because we did not rely on one massive end-to-end model or heavy live API usage throughout prediction.

Most of the system was structured, interpretable, and grounded in survey data.

The gains came more from representation and targeted fixes than from brute-force scale.

## 14. Why is this not just AI slop?

Because each part had a clear role.

- survey data grounded the person profile
- GPT helped interpret questions and shape feature logic
- the statistical closer stabilized weak blocks

It was modular, inspectable, and tuned around actual failure modes rather than just prompting for plausible answers.

## 15. What is the most honest one-line description of the system?

We built a lightweight hybrid pipeline that combined direct survey signals, some hand-engineered and GPT-assisted person features, question interpretation, and a statistical reranking layer to predict how people would answer unseen questions.

## 16. What was the final result?

Best final result:

- Correlation: 0.1638
- Accuracy: 59.1%

## 17. What wording should we avoid in the presentation?

Avoid saying:
- “We trained one model on the CSVs.”
- “The LLM predicted everything.”
- “All the features were discovered automatically.”
- “This was a pure ML pipeline.”

Those would be cleaner stories, but they would not be fully honest.

## 18. What is the safest summary to give a professor?

Say:

We built a modular hybrid system. The survey data gave us the person backbone, GPT-5.4 through Codex helped with question interpretation and some feature-design decisions, and a statistical closer helped stabilize the weak question families. The strength of the system came from being targeted and interpretable rather than being one giant black-box model.
