"""Folders of the repository. Every script and module takes its paths from here."""
import os

LIB = os.path.dirname(os.path.abspath(__file__))                # SHIELD_pipeline/shield
PIPE = os.path.dirname(LIB)                                     # SHIELD_pipeline
ROOT = os.path.dirname(PIPE) + '/'                              # repository root (dataset folders *_shield/)
RESULTS = os.path.join(PIPE, 'results') + '/'                   # scores (JSON) and predictions
CACHE = os.path.join(PIPE, 'cache') + '/'                       # split indices and expert probabilities (created by the scripts)
FIGURES = os.path.join(PIPE, 'figures') + '/'
FROZEN = os.path.join(PIPE, 'frozen.json')                      # final configuration
