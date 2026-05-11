# VeriSpan — AGI House Final Pitch Script (5-7 Mins)

---

## 🟢 Slide 1: Title & The Hook (0:00 – 0:30)
**Action:** Open `presentation.html` in full-screen.
**Script:**
> "Hi everyone, I’m [Your Name], and I built VeriSpan. We’ve all seen LLMs 'confidently hallucinate'—they lie to your face with perfect grammar. 
> 
> VeriSpan is a system designed to solve the **Calibration Problem**. We’ve trained a Llama-3.1 model to explicitly signal its confidence using a traffic-light system: **Green** for verified, **Yellow** for uncertain, and **Red** for hallucinations."

---

## 🟡 Slide 2: The Problem (0:30 – 1:15)
**Script:**
> "Look at the slide. On the left, a standard LLM output. It sounds authoritative, but it’s making up a Nobel Prize for Einstein that doesn't exist. To a user, it looks the same as the true facts. 
> 
> On the right is VeriSpan. Because the model is trained on **Verifiable Rewards**, it knows the difference between what it 'knows' and what it can 'prove.' It highlights the verified measurements in green and admits uncertainty in yellow."

---

## 🔵 Slide 3: The Grammar of Trust (1:15 – 1:45)
**Script:**
> "How does it do this? We didn't just add a wrapper. We fine-tuned the model to output a custom **XML Fact Grammar**. Every claim is wrapped in a `<fact>` tag with a color and a source URL. 
> 
> Our UI parses this in real-time. **Green** means a search source was found; **Yellow** means it's internal knowledge; **Red** means the model found a contradiction."

---

## 🟣 Slide 4: The Architecture (1:45 – 2:30)
**Script:**
> "Our architecture uses a three-stage loop. We used **DeepSeek-R1** as a Teacher to generate reasoning traces. We used **Tavily Search** as a Verifier to provide ground-truth web snippets. 
> 
> And we used **Llama-3.1 8B** as our Student. This is where the magic happens: we use **GRPO** (Group Relative Policy Optimization) to reinforce the model's ability to align its claims with the provided search results."

---

## 🟠 Slide 5: The Data Engine (2:30 – 3:00)
**Script:**
> "High-quality data is the bottleneck. We built a synthetic pipeline that generated 488 premium, verified samples. 
> 
> We ran a forensic audit to purge any corrupted context or API failures, ensuring our training signal was 100% clean. This pipeline allowed us to train a highly calibrated model at a fraction of the cost of human annotation."

---

## ⚙️ Slide 6: Technical Flex: RLVR & GRPO (3:00 – 3:45)
**Script:**
> "Let’s talk training. We used **RLVR**—Reinforcement Learning from Verifiable Rewards. Unlike standard RLHF, we don't rely on human 'vibes.' 
> 
> Our reward function is objective: it checks XML syntax, performs string-matching against search snippets, and validates URL citations. We trained for 200 steps on an A100. The model learned to maximize its reward by being **honest**, not just persuasive."

---

## 🚀 THE DEMO TRANSITION (3:45 – 4:00)
**Action:** Alt-Tab from the Slides to your **Local Gradio App** (`src/ui/app.py`).

---

## 🧪 Slide 7 (DEMO 1): Speed of Light (4:00 – 4:30)
**Action:** Click the "Speed of Light" demo button in the UI.
**Script:**
> "In this real model output, you can see the results of that training. The model knows the speed of light is 299 million m/s, but it tags it **Yellow** because it doesn't have a specific source in its current context. 
> 
> However, it found the 1676 measurement by Ole Rømer in a Britannica snippet, so it tags that **Green** and provides the link. It’s a 'Humble AI'—it only takes credit for what it can prove."

---

## 🛡️ Slide 8 (DEMO 2): Adversarial Honesty (4:30 – 5:15)
**Action:** Click the "OpenAI Founders" demo button.
**Script:**
> "This is the ultimate test of calibration. Every fact here is true, but our search verifier failed to return URLs. 
> 
> A standard model would have lied and said it was 'verified' just to look smart. VeriSpan stays **Yellow**. It refuses to give you a green checkmark unless it has the evidence in hand. This is the level of reliability required for financial or legal AI agents."

---

## 🏁 Slide 9 (LIVE): Future Vision & Q&A (5:15 – 6:00+)
**Action:** Alt-Tab to your **Colab Live Link**.
**Script:**
> "We’ve successfully ported this reasoning capability down to an 8B model. But this is just the beginning. 
>
> Moving forward, we're building:
> 1. **Multi-Source Consensus:** Requiring at least 3 independent domains to agree before a fact turns Green.
> 2. **Domain-Specific Brains:** Training adapters for Legal, Medical, and Financial compliance.
> 3. **Chrome Integration:** A browser extension that fact-checks the entire web in real-time.
> 
> I have the model running live on an A100 now. Does anyone have a fact they want me to check? Let's see if VeriSpan can verify it."
> 
> **Action:** Take a question, type it in, and take Q&A while the model generates.

---

### 💡 Stage Tips:
- **The "Wait" Flex:** If the model takes 10s to generate, tell the audience: *"Right now, the model is querying Tavily, reading the search results, and comparing them against its own weights to decide which color tag to give each sentence."*
- **The Hardest Part:** If asked, talk about the **forensic data audit**. Mention how purging the 112 'corrupted' samples was the key to stabilizing the RLVR reward signal.
