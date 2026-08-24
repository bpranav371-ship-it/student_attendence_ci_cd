import pytest
from app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    return app.test_client()

# Condition 2 & 5: Fail if Unit Tests or API fails
def test_predict_api(client):
    response = client.post('/predict', json={'cgpa': 8.5, 'coding': 85})
    assert response.status_code == 200
    assert 'placed' in response.json