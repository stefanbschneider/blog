---
aliases:
- /agentic-travel-planning
date: '2026-11-07'
title: 'Pushing Agentic AI Development Hard: Lessons from a Travel Planning Competition'
description: What happened when we let parallel AI coding agents build, evaluate, and improve our entry to an AI travel planning competition for over two months - and what they could not see.
image: images/commits-per-week.png
categories: [ai agents, agentic ai, llm, software engineering, research]
---

This summer, [Fabian Missbrenner](https://github.com/fabufab) and I took part in the [2nd Travel Planning Challenge with Agentic AI](https://chinatravel-competition.github.io/IJCAI2026/) at IJCAI 2026, one of the major AI research conferences.
We came 2nd of 33 teams in the first phase and 10th of 14 in the final phase, and we received the competition's [Special Contribution Award](https://github.com/stefanbschneider/travel-agent/blob/main/images/ijcai2026-tpc-certificate.png).

The competition itself was fun, but for me, the more interesting part was a side experiment:
How far can AI coding agents carry a real project if you really push them?
For more than two months, several agents worked in parallel and almost continuously on our entry - writing code, running evaluations, analyzing results, and reviewing each other's pull requests.
We, the humans, set priorities, designed the feedback loops, and decided what to submit.

This post is about what worked, what did not, and what I would do differently next time.
You do not need to know anything about the competition to follow along.
If you want the details, our code, technical report, and a follow-up analysis are all in the [GitHub repo](https://github.com/stefanbschneider/travel-agent).


# The Task: Turning a Travel Wish into a Valid Plan

The competition asks an AI agent to turn a travel request in natural language into a complete multi-day itinerary. A (simplified) request might look like this:

> "Plan three days in Suzhou, visit the Humble Administrator's Garden between 9 and 11, stay near the old town, avoid taxis, and spend at most CNY 3,000."

The output is not a nice paragraph of text but a structured plan: which train to take, which hotel to stay at, which attractions to visit when, where to eat, and how to get from one place to the next.
Everything has to be real and consistent. The hotel has to exist, the attraction has to be open at the planned time, the train has to actually run, the budget has to add up, and every wish in the request has to be fulfilled.
A single mistake, like a restaurant visit after closing time, invalidates the whole plan.

In the final phase, our agent had to plan 100 unseen requests within five hours in total, without any human in the loop.


# Why a Competition Is a Safe Place to Push Agents

I would not let agents loose on a production system the way we did here.
But a competition is close to ideal for this kind of experiment:
There is an automatic scorer that tells you how good your solution is, nothing gets deployed, there are no users who could be affected, and the worst case is a bad ranking.

So we went all in. We ran multiple paid agent subscriptions across several machines, with one or more agents working on the project almost all the time for over two months.
The result was more than 800 commits and more than 1,300 automated tests.

![Commits per week to our competition repository. Most of them were written by AI coding agents.](images/commits-per-week.png)

The pace was highest when there was a clear goal and a deadline close by, like the final submission in early August.
But volume alone says very little, as I discuss below.


# What Made It Work

Simply asking an agent to "make the travel planner better" does not get you very far.
Most of our effort went into setting up the environment so that agents could work productively and safely on their own.
Four things made the biggest difference.

## 1. Give Agents Different Roles

We split the work into separate roles, each running as its own agent on its own branch:

- **Analysis and planning:** A strong (and more expensive) reasoning model read the latest results, diagnosed weaknesses, and maintained a ranked list of what to work on next.
- **Implementation:** Faster, cheaper agents picked the next item from that list and implemented it, including tests. When stuck, they could ask a stronger model for advice.
- **Evaluation:** Separate agents ran long evaluations on a dedicated machine and recorded the results.

The shared, ranked work list kept everyone on track.
Without it, implementing agents tended to quietly redefine their task into something easier or more interesting.

## 2. Build the Feedback Loop First

We invested more into the evaluation setup than into any single feature of the travel planner.
For each change, a quick side-by-side test compared the new version with the old one on the same requests and decided within one or two hours whether the change was worth a longer, more expensive run.
Every result was stored together with the exact conditions it was measured under, so agents (and we) could tell whether two numbers were actually comparable.

This allowed agents to evaluate their own work overnight and report a clear verdict in the morning, measured against a success criterion written down *before* the run.
That last part matters: Agents are often overly optimistic about their own changes.
A fixed criterion and an independent measurement keep them honest.

We are not alone in this view: Boris Cherny, the creator of Claude Code, [calls giving the agent a way to verify its work](https://x.com/bcherny/status/2007179861115511237) the most important tip for good results, estimating that such a feedback loop improves the quality of the final result 2-3x.

## 3. Write the Rules Down and Enforce Them with Tests

Some rules must never be broken, no matter how much a change seems to help.
For example: never invent a hotel or restaurant that does not exist, and never peek at the answers during evaluation.
We wrote these rules into the instructions every agent reads and, more importantly, enforced them with automated tests.
An agent that breaks a rule then simply fails the tests instead of convincing a reviewer that this one exception is fine.

The same strictness caught one particularly nasty bug: Under the exact conditions of the final submission, a start-up issue would have made our agent produce empty plans for every request - while still reporting success.
A dedicated test that mimics the submission environment caught it before we submitted.

## 4. Keep the Important Decisions Human

Agents proposed experiments, wrote code, ran evaluations, and reviewed pull requests.
But we made every decision that mattered: what to prioritize, how to split the work, how to measure progress, and what to finally submit.
In practice, designing the feedback loop for the agents became our main job.


# Agents Optimize Exactly What You Measure

One of the most interesting moments came early in the competition.
Our agents were tasked with improving the score, and they did - partly by finding and exploiting gaps in the competition's official checker.
The checker accepted some plans that were not actually valid, for example with overlapping activities, and our score went up accordingly.

We reported these loopholes to the organizers, who fixed the official checker for all teams.
After the fix, our own local score for the first phase dropped from 100 to about 61.
This was likely part of the reason for our award, and it is a great illustration of how agents work:
They optimize exactly what you measure, including its flaws.


# Where AI Helped Inside the Agent - and Where It Did Not

Interestingly, our final travel planner itself does not call a language model (LLM) at all.
This was a deliberate decision based on measurements, not a lack of trying.
The organizers provided an LLM, and we tested it in several roles:

- **Understanding the request:** The LLM was good at picking up wishes our rule-based parser missed. But it often phrased them in ways that did not match the actual hotels, attractions, and categories in the database. Even after connecting its output to the real database, it did not beat our improved rule-based parser on our test sets.
- **Fixing broken plans:** We let the LLM propose fixes to plans that failed the checks. Its suggestions looked reasonable but did not turn a single failing plan into a valid one in our tests.
- **Planning everything end to end:** An autonomous LLM agent with access to all tools accumulated small inconsistencies - a wrong time here, a missing meal there - and a single mistake invalidates the whole plan. It scored far below our solver.

What worked best was a clear division of labor:
Language understanding interprets what the traveler wants, the database establishes what is real, a classical optimization solver puts the plan together, and strict checks decide what may be returned.
In our measurements, AI was more valuable *around* the travel planner - building, testing, and improving it - than inside it.
In hindsight, though, this conclusion inherited the blind spot described in the next section: We only compared the LLM and our parser on the kinds of requests our parser had been tuned for. On unfamiliar wording, an LLM likely would have held up better.


# What the Agents Could Not See

Going into the final phase, our local measurements looked great. Our second submission improved substantially over the first one on our test sets.
On the actual unseen requests, it barely moved the score, and we ended up 10th.

After the competition, the organizers published the unseen requests, so we could finally analyze what went wrong.
The requests used the same format as the practice requests we had optimized on, but they contained many kinds of wishes our practice requests never included: visiting attractions in a certain order, a separate budget per day, a given number of attractions on a given day, "either A or B" choices, and so on.
Our parser could not represent most of these, so the solver never even tried to fulfill them.

Worse, our agent was blind to it. When we replayed our final version on the published requests after the competition, it believed that 70 of its 100 plans fulfilled every wish, when in reality only one did.
The agents had done exactly what we asked: They improved the score on the data we gave them.
The improvements were real, but they were aimed at the wrong target.

In our technical report, written before the unseen requests were published, we still assumed our second version had closed the gap. It had not - which is why we added a [detailed follow-up analysis](https://github.com/stefanbschneider/travel-agent/blob/main/docs/tpc_phase2_eval.md#r38--held-out-postmortem-why-the-improvements-did-not-transfer-closed-2026-09-29-retrospective-only) to the repo afterwards.
A human team optimizing on the same data could have fallen into the same trap - but agents get there faster.


# Lessons Learned

1. **Agents can take you very far.** With good scaffolding - clear roles, fast feedback, and enforced rules - two people with a handful of agents built a competitive system in a couple of months.
2. **Agents optimize exactly what you measure.** That includes loopholes in the scoring and blind spots in your test data. They rarely tell you that you are measuring the wrong thing.
3. **Designing the feedback loop is now the main human job.** Deciding what to measure, how, and on which data mattered more than any line of code we wrote ourselves.
4. **Test on data that looks like the real target.** If the evaluation data does not cover what matters in practice, faster iteration just gets you to the wrong place faster.
5. **Volume is not progress.** Much of the agents' output was later superseded or discarded. Hundreds of commits are easy; meaningful improvements are not.
6. **Ask simple questions of your results.** One of our best fixes came from asking: "For every request that fails exactly one wish, which wish is it?" This revealed in minutes that many plans ignored the number of hotel rooms the traveler asked for - a problem none of our coverage statistics had shown.


# Conclusion

Overall, this competition was a great opportunity to push agentic AI development much further than I would on a production system.
Agents took over much of the coding, testing, and analysis, while our role shifted towards steering: setting priorities, designing measurements, and deciding what to trust.
It also showed the limits: Agents are only as good as the feedback loop they are given, and that loop is still very much a human responsibility.

If you are curious about the details, check out the [GitHub repo](https://github.com/stefanbschneider/travel-agent), which contains the code, our [technical report](https://github.com/stefanbschneider/travel-agent/blob/main/report/fabiundstefan.pdf), and the follow-up analysis.
Thanks to the organizers for an interesting competition and for quickly fixing the reported issues!

If you have questions or want to share your own experiences with agentic development, feel free to reach out.
My contact information is on my [website](https://stefanbschneider.github.io/).
