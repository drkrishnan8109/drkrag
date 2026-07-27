# drkrag
RAG Pipeline 

The pipeline ingests data from all pdfs in a directory. It then chunks the text and uses an embedding model to embed the chunks into Vector database. 
The user query is then vectorised to search for similar chunks. The user query, along with retrieved documents is passed to LLM. LLM acts as an AI aSssitant to give described results, with the source and confidence score of results. 
