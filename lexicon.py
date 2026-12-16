"""Curated technical vocabulary: written form + how a recognizer is likely to write it when spoken.

Used for (a) decoy reference spellings in rule data, (b) teacher prompts for technical dictation.
`spoken` lists plausible recognizer outputs (lowercase, no punctuation); the first is the plain reading.
"""
import json
import re

# term: optional explicit spoken/misheard forms (otherwise derived by verbalize()).
TERMS = {
    "languages": {
        "Python": [], "JavaScript": ["java script"], "TypeScript": ["type script"], "Rust": [], "Go": [], "Golang": ["go lang"],
        "Java": [], "Kotlin": [], "Swift": [], "C++": ["c plus plus"], "C#": ["c sharp"], "Ruby": [], "PHP": ["p h p"],
        "Bash": [], "SQL": ["sequel", "s q l"], "GraphQL": ["graph q l", "graph ql"], "HTML": ["h t m l"], "CSS": ["c s s"],
        "Dart": [], "Scala": [], "Elixir": [], "Haskell": [], "Lua": [], "Zig": [], "WebAssembly": ["web assembly"], "YAML": ["yamel", "yaml"],
        "JSON": ["jason", "j son"], "TOML": ["tom l"], "Markdown": ["mark down"], "Regex": ["reg ex", "rejects"],
    },
    "frameworks": {
        "React": [], "Next.js": ["next js", "next jay es"], "Vue": ["view"], "Nuxt": ["nucks"], "Svelte": ["svelt"], "SvelteKit": ["svelte kit"],
        "Angular": [], "Remix": [], "Astro": [], "Vite": ["veet", "vite"], "Webpack": ["web pack"], "Tailwind": ["tail wind"],
        "Node.js": ["node js"], "Express": [], "NestJS": ["nest js"], "Deno": ["dino"], "Bun": ["bun"], "Django": ["jango"],
        "Flask": [], "FastAPI": ["fast api", "fast a p i"], "Pydantic": ["pie dantic", "pydantic"], "Spring Boot": ["spring boot"],
        "Rails": [], "Laravel": [], "Flutter": [], "React Native": [], "SwiftUI": ["swift ui", "swift u i"], "Jetpack Compose": [],
        "Electron": [], "Tauri": ["tori", "tauri"], "PyTorch": ["pie torch", "py torch"], "TensorFlow": ["tensor flow"], "JAX": ["jacks"],
        "NumPy": ["num pie", "numpy"], "pandas": [], "Polars": ["polars"], "scikit-learn": ["sci kit learn", "scikit learn"],
        "Hugging Face": ["hugging face"], "LangChain": ["lang chain"], "LlamaIndex": ["llama index"], "vLLM": ["v l l m", "vllm"],
        "llama.cpp": ["llama cpp", "llama dot cpp"], "MLX": ["m l x"], "ONNX": ["onyx", "o n n x"], "CUDA": ["cuda", "kuda"],
        "Metal": [], "Core ML": ["core m l"], "Unsloth": ["un sloth"], "Prisma": [], "Drizzle": [], "Sequelize": ["sequelize"],
        "Redux": ["re ducks"], "Zustand": ["zoo stand"], "TanStack Query": ["tan stack query"], "tRPC": ["t r p c"], "Jest": [],
        "Vitest": ["vi test", "vee test"], "Playwright": ["play right"], "Cypress": [], "pytest": ["pie test", "py test"], "Storybook": ["story book"],
    },
    "tools": {
        "Git": [], "GitHub": ["git hub"], "GitLab": ["git lab"], "npm": ["n p m"], "pnpm": ["p n p m"], "Yarn": [], "pip": [],
        "uv": ["u v"], "Poetry": [], "Cargo": [], "Homebrew": ["home brew"], "Docker": [], "Docker Compose": ["docker compose"],
        "Kubernetes": ["kubernetes", "cooper netties"], "kubectl": ["cube control", "cube cuttle", "kube c t l"], "Helm": [],
        "Terraform": ["terra form"], "Ansible": [], "nginx": ["engine x"], "Redis": [], "PostgreSQL": ["postgres", "post gress", "postgre sequel"],
        "MySQL": ["my sequel", "my s q l"], "SQLite": ["sequel lite", "s q lite"], "MongoDB": ["mongo d b", "mongo db"], "Elasticsearch": ["elastic search"],
        "Kafka": [], "RabbitMQ": ["rabbit m q"], "Grafana": [], "Prometheus": [], "Sentry": [], "Datadog": ["data dog"], "Jira": ["jeera"],
        "Confluence": [], "Slack": [], "Notion": [], "Figma": [], "Linear": [], "VS Code": ["v s code", "vs code"], "Xcode": ["x code"],
        "Cursor": [], "Neovim": ["neo vim"], "tmux": ["t mux", "tee mux"], "zsh": ["z s h", "zee shell"], "sudo": ["sue doe", "pseudo"],
        "SSH": ["s s h"], "curl": ["curl", "c url"], "jq": ["j q"], "grep": [], "ripgrep": ["rip grep"], "Makefile": ["make file"],
        "ESLint": ["e s lint", "es lint"], "Prettier": ["prettier"], "Ruff": ["ruff", "rough"], "mypy": ["my pie"], "Clippy": [],
        "Copilot": ["co pilot"], "Claude Code": [], "ChatGPT": ["chat g p t"], "Ollama": ["o llama"], "LM Studio": ["l m studio"],
        "Wireshark": ["wire shark"], "Postman": ["post man"], "Swagger": [], "OpenAPI": ["open api", "open a p i"],
    },
    "cloud": {
        "AWS": ["a w s"], "S3": ["s three"], "EC2": ["e c two"], "Lambda": [], "CloudFront": ["cloud front"], "DynamoDB": ["dynamo d b"],
        "IAM": ["i am", "i a m"], "GCP": ["g c p"], "BigQuery": ["big query"], "Cloud Run": [], "Firebase": ["fire base"],
        "Firestore": ["fire store"], "Azure": ["azure", "ajur"], "Vercel": ["versel", "for sell"], "Netlify": ["net lify"],
        "Cloudflare": ["cloud flare"], "Supabase": ["supa base", "super base"], "Render": [], "Fly.io": ["fly io", "fly dot io"],
        "Heroku": [], "DigitalOcean": ["digital ocean"], "Stripe": [], "Razorpay": ["razor pay"], "Twilio": [], "Auth0": ["auth zero"],
        "Clerk": [], "OAuth": ["o auth", "oh auth"], "JWT": ["j w t", "jot"], "SAML": ["sam l"], "SSO": ["s s o"], "CDN": ["c d n"],
        "DNS": ["d n s"], "TLS": ["t l s"], "HTTPS": ["h t t p s"], "REST": ["rest"], "gRPC": ["g r p c"], "WebSocket": ["web socket"],
        "Webhook": ["web hook"], "CI/CD": ["c i c d", "ci cd"], "GitHub Actions": ["git hub actions"], "Kubernetes pod": ["kubernetes pod"],
    },
    "concepts": {
        "API": ["a p i", "api"], "SDK": ["s d k"], "CLI": ["c l i"], "UI": ["u i"], "UX": ["u x"], "URL": ["u r l", "earl"],
        "UUID": ["u u i d"], "regex": ["reg ex"], "middleware": ["middle ware"], "endpoint": ["end point"], "backend": ["back end"],
        "frontend": ["front end"], "localhost": ["local host"], "env var": ["env var", "environment variable"], "PR": ["p r"],
        "pull request": [], "merge conflict": [], "rebase": ["re base"], "cherry-pick": ["cherry pick"], "hotfix": ["hot fix"],
        "refactor": ["re factor"], "linter": [], "debugger": [], "breakpoint": ["break point"], "stack trace": [], "null pointer": [],
        "race condition": [], "deadlock": ["dead lock"], "memory leak": [], "cache": ["cash"], "cache miss": ["cash miss"],
        "latency": [], "throughput": ["through put"], "p99": ["p ninety nine"], "SLA": ["s l a"], "LLM": ["l l m"], "RAG": ["rag"],
        "embedding": [], "fine-tuning": ["fine tuning"], "LoRA": ["lora", "laura"], "GPU": ["g p u"], "VRAM": ["v ram"],
        "tokenizer": ["token izer"], "inference": [], "quantization": [], "GGUF": ["g g u f"], "async": ["a sync"], "await": [],
        "callback": ["call back"], "closure": [], "mutex": ["mute ex"], "enum": ["e num", "enum"], "struct": [], "trait": [],
        "generic": [], "lambda": [], "monorepo": ["mono repo"], "submodule": ["sub module"], "dependency": [], "lockfile": ["lock file"],
        "schema": ["skeema", "schema"], "migration": [], "ORM": ["o r m"], "index": [], "foreign key": [], "primary key": [],
        "staging": [], "production": [], "rollback": ["roll back"], "feature flag": [], "A/B test": ["a b test"], "OKR": ["o k r"],
        "standup": ["stand up"], "sprint": [], "retro": [], "backlog": ["back log"], "roadmap": ["road map"], "MVP": ["m v p"],
    },
    "identifiers": {
        "useEffect": ["use effect"], "useState": ["use state"], "useMemo": ["use memo"], "useCallback": ["use callback"],
        "useRef": ["use ref"], "getServerSideProps": ["get server side props"], "onClick": ["on click"], "className": ["class name"],
        "userId": ["user id"], "accessToken": ["access token"], "refreshToken": ["refresh token"], "isLoading": ["is loading"],
        "handleSubmit": ["handle submit"], "fetchData": ["fetch data"], "createdAt": ["created at"], "updated_at": ["updated underscore at", "updated at"],
        "user_id": ["user underscore id"], "snake_case": ["snake case"], "camelCase": ["camel case"], "__init__": ["dunder init"],
        "self": [], "this": [], "async fn": ["async fn", "a sync function"], "console.log": ["console dot log", "console log"],
        "print()": ["print"], "README.md": ["read me dot md", "readme"], "package.json": ["package dot json", "package jason"],
        "tsconfig.json": ["ts config dot json", "ts config"], ".env": ["dot env"], ".gitignore": ["dot git ignore", "git ignore"],
        "Dockerfile": ["docker file"], "docker-compose.yml": ["docker compose dot yml", "docker compose yaml"], "Cargo.toml": ["cargo dot toml", "cargo toml"],
        "pyproject.toml": ["pie project dot toml", "py project toml"], "requirements.txt": ["requirements dot txt", "requirements text"],
        "index.ts": ["index dot ts"], "main.rs": ["main dot rs"], "app.py": ["app dot py"], "src/components": ["src slash components", "source components"],
        "localhost:3000": ["local host colon three thousand", "local host three thousand"], "localhost:8080": ["local host eight zero eight zero", "local host eighty eighty"],
        "127.0.0.1": ["one twenty seven dot zero dot zero dot one"], "v2.3.1": ["v two point three point one", "version two point three point one"],
        "npm install": ["n p m install"], "npm run dev": ["n p m run dev"], "git push --force": ["git push force", "git push dash dash force"],
        "git rebase -i": ["git rebase dash i", "git rebase interactive"], "cd ..": ["cd dot dot", "c d dot dot"], "ls -la": ["l s dash l a"],
        "HTTP 404": ["four oh four", "h t t p four zero four"], "500 error": ["five hundred error"], "200 OK": ["two hundred ok"],
        "main branch": [], "feature branch": [], "origin/main": ["origin slash main", "origin main"],
    },
}


def verbalize(term):
    """Plain spoken reading of a written technical term."""
    t = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", term)          # camelCase -> camel Case
    t = t.replace(".", " dot ").replace("/", " slash ").replace("_", " underscore ").replace(":", " colon ")
    t = t.replace("-", " ").replace("#", " sharp ").replace("+", " plus ").replace("@", " at ")
    return re.sub(r"\s+", " ", t).strip().lower()


def entries():
    for cat, terms in TERMS.items():
        for term, spoken in terms.items():
            forms = list(dict.fromkeys([*spoken, verbalize(term)]))
            yield {"term": term, "category": cat, "spoken": forms}


if __name__ == "__main__":
    import os
    os.makedirs("data/lexicon", exist_ok=True)
    rows = list(entries())
    with open("data/lexicon/tech_terms.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), "terms", dict(Counter(r["category"] for r in rows)))
    for r in rows[::40]:
        print(" ", r["term"], "->", r["spoken"])
