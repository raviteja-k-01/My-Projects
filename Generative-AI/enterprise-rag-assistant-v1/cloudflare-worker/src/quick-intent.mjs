// Deterministic fast-path only for unambiguous conversational intent.
// Do not guess intent for policy-related or mixed questions; those use RAG.
// Keep self-contained: the same function is inserted into the browser client.
export function classifyQuickIntent(input) {
  const question = String(input ?? '').trim();
  if (!question || question.length > 100) return { kind: 'policy' };
  const text = question.normalize('NFKC').toLowerCase()
    .replace(/[’']/g, '')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ').trim();
  const greetings = new Set([
    'hi', 'hello', 'hey', 'hello there', 'hi there', 'hey there',
    'yo', 'sup', 'whats up', 'hi whats up', 'hey whats up', 'hello whats up',
    'how are you', 'hi how are you', 'hello how are you',
    'hows it going', 'how is it going', 'good morning', 'good afternoon',
    'good evening', 'greetings',
  ]);
  const thanks = new Set(['thanks', 'thank you', 'thank you so much', 'thanks a lot']);
  const farewell = new Set(['bye', 'goodbye', 'see you', 'see you later']);
  if (greetings.has(text)) return {
    kind: 'greeting',
    answer: 'Hi! I can help you understand workplace policies. What would you like to know?',
  };
  if (thanks.has(text)) return {
    kind: 'greeting',
    answer: 'You’re welcome. Feel free to ask another workplace-policy question.',
  };
  if (farewell.has(text)) return {
    kind: 'greeting',
    answer: 'Goodbye! I’m here whenever you need help with a workplace policy.',
  };
  // Strictly anchored examples. Avoid diverting questions that mention policy,
  // rules, employees, access, leave, safety, HR, or any mixed intent.
  const clearlyOutside = [
    /^(?:tell me|give me) (?:a |an )?(?:joke|riddle)$/u,
    /^(?:write|tell) (?:me )?(?:a |an )?(?:poem|story)$/u,
    /^(?:what is|whats|how is) the weather(?: like)?(?: in [\p{L}\p{N} ]+)?$/u,
    /^(?:what is|whats) the (?:time|capital of [\p{L} ]+)$/u,
    /^(?:how (?:do i|to) )?(?:bake|cook) (?:a |an )?(?:cake|pizza|omelette)$/u,
    /^(?:what is|whats) \d+ (?:plus|minus|times|multiplied by|divided by) \d+$/u,
  ];
  if (clearlyOutside.some(re => re.test(text))) return {
    kind: 'out_of_scope',
    answer: 'I focus on workplace policies and procedures. Ask me about topics like leave, access, onboarding, or offboarding.',
  };
  return { kind: 'policy' };
}
