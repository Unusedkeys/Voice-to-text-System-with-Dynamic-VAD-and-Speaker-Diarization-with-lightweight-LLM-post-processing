import requests, json
base='http://127.0.0.1:11434'

def try_get(path):
    url = base + path
    try:
        r = requests.get(url, timeout=5)
        print(f'GET {path} ->', r.status_code)
        try:
            print(json.dumps(r.json(), indent=2)[:2000])
        except Exception:
            print(r.text[:2000])
    except Exception as e:
        print(f'GET {path} ERR:', e)


def try_post(path, payload):
    url = base + path
    try:
        r = requests.post(url, json=payload, timeout=30)
        print(f'POST {path} ->', r.status_code)
        try:
            print(json.dumps(r.json(), indent=2)[:2000])
        except Exception:
            print(r.text[:2000])
    except Exception as e:
        print(f'POST {path} ERR:', e)

if __name__ == '__main__':
    print('Probing Ollama API at', base)
    try_get('/api')
    try_get('/api/tags')
    try_get('/api/models')
    # Common candidate endpoints for pulling models
    candidates = ['/api/pull','/api/models/pull','/api/images/pull','/api/models','/api/commands','/api/generate']
    for ep in candidates:
        try_get(ep)

    # Attempt to pull via some endpoints
    payload = {'model':'tinyllama'}
    for ep in ['/api/pull','/api/models/pull','/api/images/pull']:
        try_post(ep, payload)

    print('\nProbe complete')
