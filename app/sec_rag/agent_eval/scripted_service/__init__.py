"""The scripted service of the behaviour layer: the sec-rag service fed from a case's data.

The real HTTP server, transport and application of the pipeline answer; only the outside world
(SEC, parser, embeddings, reranker, XBRL rows, stores) is replaced, and it is filled from the
``service`` object of a behaviour case. ``data`` holds that object's model and validator and
imports little, so that cases can be loaded without composing the service; ``server`` starts
and stops it and logs the requests it receives.
"""
