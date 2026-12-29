
## Plan to use prover9 and mace4

Mace4 : Checks if there exists a possibility for Retrieved content is possible possible.
Prover 9 : Tries to prove that the result statement is true or false or unprovable.

Pipeline : 

1. Translate Retrieved content to normalized semantic sentences using a LLM.
2. Extract statements to FOL using NLTK package.
3. Translate and check with mace4
3. Generate response using an LLM based on the original retrieved content (to preserve original meaning)
4. Translate and try to prove using Prover9