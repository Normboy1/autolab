# Getting hired for flight software at Boeing

Checked 25 December 2026. Postings close quickly: read the current one before applying.

## How it works

1. **Apply** on [Boeing's careers site](https://jobs.boeing.com/faq); nowhere else is real. You can't edit an application once it is sent.
2. **Assessment**, for some roles. They tell you.
3. **Interview** with a panel of two to four people: employees, often a subject expert and a hiring leader. The questions are about what you
   have done: "Tell me about a time when…". Boeing asks for STAR answers: situation, task, action, result.
4. **Skills demonstration**, for some roles: a coding challenge, case study or presentation. The recruiter says so beforehand.
5. **Offer**, subject to checks such as background, education and past jobs, and a drug test where the policy applies.

Source: Boeing's [interview preparation guide](https://tbcdn.talentbrew.com/company/185/cms/pdfs/boeing_interviewprepguide.pdf) and
[FAQ](https://jobs.boeing.com/faq).

## What the postings ask for, and what is here

Taken mainly from two postings that were open on that date: [Associate Mission Systems Software Engineer,
Embedded](https://jobs.boeing.com/en/job/berkeley/associate-missions-systems-software-engineer-embedded/185/100143317936) and [Embedded
Software Engineer](https://jobs.boeing.com/en/job/kirtland-kirtland-air-force-base-auxiliary-field/embedded-software-engineer-associate-mid-level-or-lead/185/101330235312).

| They ask for | In this repo |
|---|---|
| C or C++, embedded real-time software | [`ofp/src/fc.c`](ofp/src/fc.c): fixed 50 Hz step, no heap |
| Operational flight program experience (preferred) | The same program flies the simulated 767 |
| All life-cycle phases: requirements, design, code, test, documents | [`ofp/`](ofp/): traced from requirement to test result |
| Safety-critical practice (DO-178 is named in older Boeing postings) | MC/DC coverage, requirement-based tests, failure handling. Practice, not compliance |
| Finding memory and timing problems | Address and undefined-behaviour checks, timing in [`ofp/verify.py`](ofp/verify.py) |
| CI/CD, Git | [`boeing.yml`](../.github/workflows/boeing.yml) runs all of it on every push |
| Real-time operating system: VxWorks, FreeRTOS | [`rtos/`](rtos/): the program as FreeRTOS tasks on a simulated kernel, checked against the real one. **Not yet on a board**: the best next step |
| Hardware in the loop | **Missing** for the 767. The board above, wired to the simulator, would be it |

## What a repo can't give you

- A bachelor's degree, listed as required in both.
- About two years of related experience, or for the associate role an equivalent mix of education and experience.
- U.S. citizenship and a security clearance: both of these are defence jobs. Commercial-aeroplane roles can differ, so check each posting.

## Make it yours

The panel asks how *you* did it, and the first version of this code was written by an AI assistant. Say so if asked. What counts is what you can
explain and what you did next:

- Build HLR-022 in [`ofp/`](ofp/README.md) yourself, from requirement to passing report. That is a full STAR story.
- Write your own autopilot in [`my_fsw.py`](my_fsw.py) and keep notes on what went wrong.
- Be ready for: why the middle of three sensors but no vote with two? Why hold the last output before disengaging? What does MC/DC prove, and
  what did it miss here? What would certification still need?

Never bring proprietary or confidential work to an interview: Boeing's guide says so too.
