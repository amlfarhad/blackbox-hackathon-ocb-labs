# Bold Variant 1: Latent Trait Mapper

## Goal
Build the variant most likely to survive the jump from structured training surveys to unseen, more casual test questions.

## Core Idea
Instead of predicting from past question patterns, this variant predicts from latent psychological dimensions. It maps each new question into a small set of underlying traits, then uses each person's psychometric profile to infer the most likely answer.

This is the most train-to-test robust version because it assumes the wording will change but the person will not.

## Why This Should Generalize Best
- It does not depend on repeated question wording.
- It does not need close analogues in the training data.
- It treats new questions as measurements of latent traits like openness, self-monitoring, social confidence, impulsivity, novelty-seeking, fairness, and tech comfort.
- It aligns with the brief's core challenge: predicting how a person would answer entirely new questions.

## Conceptual Pipeline
1. Build a person-level latent profile from Survey 1, 2, and 3.
2. Reduce raw variables into interpretable dimensions:
   - social expressiveness
   - conformity vs uniqueness
   - novelty/adventure seeking
   - self-presentation sensitivity
   - impulsivity / discipline
   - emotional stability
   - fairness / prosociality
   - risk tolerance
   - tech openness / curiosity
3. For each new question, classify which dimensions it taps.
4. Score the person's likely tendency on those dimensions.
5. Convert that tendency into the answer scale for the question.

## Example
Question: "Would you ever let an AI pick your outfit for a first date?"

Likely dimensions:
- openness
- self-monitoring
- need for uniqueness
- social risk tolerance
- comfort delegating decisions

This variant would not ask, "Have we seen this exact kind of question before?"
It would ask, "What combination of latent traits would make someone say yes, no, or only jokingly yes?"

## Strengths
- Strongest defense against distribution shift
- Cleanest methodology story
- Least dependent on prompt tricks
- Most likely to hold up when test questions feel playful, lifestyle-based, or socially framed

## Weaknesses
- Requires a good question-to-trait mapper
- Can feel too abstract if not grounded in examples
- May miss personal style or humor if the profile is too clinical

## Best Use
Use this as the most principled generalization-first variant. It should be one of the first systems you build because it gives you the cleanest baseline for unseen-question robustness.

## What Would Make It Win
- A strong latent feature set
- Reliable question-dimension mapping
- Good handling of different response formats

## What Would Make It Fail
- Poor trait mapping for playful or social questions
- Overly academic dimensions that miss real-world expression
- Too much smoothing toward average behavior
