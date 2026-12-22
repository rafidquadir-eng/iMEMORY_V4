import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from verify_cycle import inventory

def test_empty_collection_fails():
    with pytest.raises(ValueError):inventory({'current':[],'matched':[]})
