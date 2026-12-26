SHELL := /bin/bash
COLMAP_RECON_DIR = /home/newton/forks/Colmap/workspaces
WORKSPACES_ROOT = workspaces
RECON_DATA_ROOT = data/reconstructions

.PHONY: publish-workspace-to-colmap clone-workspace start link-images check-workspaces

publish-workspace-to-colmap:
	@# 1. Validação de Argumentos
	@if [ -z "$(path)" ] || [ -z "$(name)" ]; then \
		echo "⚠️  Uso incorreto."; \
		echo "   Execute: make publish-workspace-to-colmap path=pasta_origem name=nome_destino"; \
		exit 1; \
	fi

	@# 2. Definição dos caminhos completos
	# Aqui concatenamos 'workspaces/' com o nome que você passou
	$(eval SOURCE_DIR := $(WORKSPACES_ROOT)/$(path))
	$(eval TARGET_DIR := $(COLMAP_RECON_DIR)/$(name))

	@# 3. Verificação: A pasta de origem existe?
	@if [ ! -d "$(SOURCE_DIR)" ]; then \
		echo "❌ ERRO: A pasta de origem não foi encontrada:"; \
		echo "   -> $(SOURCE_DIR)"; \
		echo "   Verifique se o nome está correto dentro da pasta workspaces."; \
		exit 1; \
	fi

	@# 3.5. Verificação: A escala foi configurada?
	@if [ ! -f "$(SOURCE_DIR)/workspace_config.json" ]; then \
		echo "❌ ERRO: Escala não definida."; \
		echo "   Configure a escala no SCutie antes de publicar."; \
		echo "   (Menu: Workspace > Configurar Escala...)"; \
		exit 1; \
	fi

	@# 4. Verificação: O destino já existe? (Proteção contra overwrite)
	@if [ -d "$(TARGET_DIR)" ]; then \
		echo "❌ ERRO: Já existe um projeto com esse nome no destino:"; \
		echo "   -> $(TARGET_DIR)"; \
		echo "   Escolha outro 'name' ou apague a pasta de destino manualmente."; \
		exit 1; \
	fi

	@# 5. Execução da Cópia
	@echo "📦 Publicando workspace..."
	@echo "   📂 Origem: $(SOURCE_DIR)"
	@echo "   📂 Destino: $(TARGET_DIR)"
	@mkdir -p "$(COLMAP_RECON_DIR)"
	@# -L: resolve os links (ex.: images -> data/reconstructions/<base>/images) e copia
	@# o conteúdo real; o link relativo ficaria quebrado dentro do repositório do Colmap.
	@cp -rL "$(SOURCE_DIR)" "$(TARGET_DIR)"
	@# Proveniência: registra de qual workspace do SCutie veio. Outras etapas podem
	@# acrescentar chaves a este mesmo arquivo depois (ver README).
	@printf '{\n    "scutie": "%s"\n}\n' "$(path)" > "$(TARGET_DIR)/origin.json"
	@echo "   🧾 Origem registrada em $(TARGET_DIR)/origin.json"
	@# Referencial de gravidade: só no workspace publicado (a cópia do SCutie não muda).
	@# Preserva as demais chaves (escala etc.); o Colmap lê "scene_frame" em src/config.py.
	@python3 -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); d['scene_frame']='gravity'; json.dump(d, open(p,'w'), indent=4); open(p,'a').write('\n')" "$(TARGET_DIR)/workspace_config.json"
	@echo "   🧭 scene_frame = gravity em $(TARGET_DIR)/workspace_config.json"
	@echo "✅ Sucesso! Dados copiados para reconstructions."

clone-workspace:
	@# 1. Validação de Argumentos
	@if [ -z "$(src)" ] || [ -z "$(dest)" ]; then \
		echo "⚠️  Uso incorreto."; \
		echo "   Execute: make clone-workspace src=workspace_original dest=workspace_clonado"; \
		exit 1; \
	fi

	@# 2. Definição dos caminhos completos
	# Aqui manipulamos caminhos estritamente dentro de WORKSPACES_ROOT
	$(eval SOURCE_DIR := $(WORKSPACES_ROOT)/$(src))
	$(eval TARGET_DIR := $(WORKSPACES_ROOT)/$(dest))

	@# 3. Verificação: A pasta de origem existe?
	@if [ ! -d "$(SOURCE_DIR)" ]; then \
		echo "❌ ERRO: O workspace de origem não foi encontrado:"; \
		echo "   -> $(SOURCE_DIR)"; \
		echo "   Verifique se o nome está correto na pasta de workspaces."; \
		exit 1; \
	fi

	@# 4. Verificação: O destino já existe? (Proteção contra overwrite)
	@if [ -d "$(TARGET_DIR)" ]; then \
		echo "❌ ERRO: Já existe um workspace com o nome de destino:"; \
		echo "   -> $(TARGET_DIR)"; \
		echo "   Escolha outro 'dest' ou apague a pasta existente manualmente."; \
		exit 1; \
	fi

	@# 5. Execução da Cópia
	@echo "🔄 Clonando workspace..."
	@echo "   📂 Origem:  $(SOURCE_DIR)"
	@echo "   📂 Destino: $(TARGET_DIR)"
	@# cp -r copia links como links: images continua apontando para data/reconstructions.
	@cp -r "$(SOURCE_DIR)" "$(TARGET_DIR)"
	@echo "✅ Sucesso! Workspace clonado perfeitamente."

link-images:
	@# 1. Validação de Argumentos
	@if [ -z "$(src)" ] || [ -z "$(dest)" ]; then \
		echo "⚠️  Uso incorreto."; \
		echo "   Execute: make link-images src=base_dataset dest=nome_do_workspace"; \
		echo "   Ex.:     make link-images src=iph_solo_superior_ds15 dest=iph_solo_superior_ds15_v11"; \
		exit 1; \
	fi

	$(eval SOURCE_DIR := $(RECON_DATA_ROOT)/$(src)/images)
	$(eval TARGET_DIR := $(WORKSPACES_ROOT)/$(dest))

	@# 2. Verificação: a base canônica existe e é real (não é link)?
	@if [ ! -d "$(SOURCE_DIR)" ] || [ -L "$(SOURCE_DIR)" ]; then \
		echo "❌ ERRO: Imagens canônicas não encontradas (ou são um link):"; \
		echo "   -> $(SOURCE_DIR)"; \
		exit 1; \
	fi

	@# 3. Verificação: o destino já tem images (real ou link)?
	@if [ -e "$(TARGET_DIR)/images" ] || [ -L "$(TARGET_DIR)/images" ]; then \
		echo "❌ ERRO: O workspace já possui 'images':"; \
		echo "   -> $(TARGET_DIR)/images"; \
		echo "   Remova manualmente antes de re-linkar."; \
		exit 1; \
	fi

	@# 4. Criação do link relativo (cria a pasta do workspace se ainda não existir)
	@mkdir -p "$(TARGET_DIR)"
	@ln -s "../../$(SOURCE_DIR)" "$(TARGET_DIR)/images"
	@echo "✅ $(TARGET_DIR)/images -> ../../$(SOURCE_DIR) ($$(ls "$(TARGET_DIR)/images/" | wc -l) imagens)"

check-workspaces:
	@# Lista o tipo de 'images' de cada workspace e acusa links quebrados.
	@status=0; \
	for w in $(WORKSPACES_ROOT)/*/; do \
		w=$${w%/}; \
		if [ -L "$$w/images" ]; then \
			if [ -d "$$w/images" ]; then echo "🔗 $$w/images -> $$(readlink "$$w/images")"; \
			else echo "❌ QUEBRADO: $$w/images -> $$(readlink "$$w/images")"; status=1; fi; \
		elif [ -d "$$w/images" ]; then echo "📁 $$w/images (cópia física)"; \
		else echo "⚠️  $$w sem images"; fi; \
	done; \
	exit $$status

start:
	@# 1. Validação de Argumentos
	@if [ -z "$(workspace)" ]; then \
		echo "⚠️  Uso incorreto."; \
		echo "   Execute: make start workspace=nome_do_workspace"; \
		exit 1; \
	fi

	@# 2. Definição dos caminhos completos
	$(eval TARGET_WORKSPACE := $(WORKSPACES_ROOT)/$(workspace))

	@# 3. Verificação: A pasta de workspace existe?
	@if [ ! -d "$(TARGET_WORKSPACE)" ]; then \
		echo "❌ ERRO: O workspace não foi encontrado:"; \
		echo "   -> $(TARGET_WORKSPACE)"; \
		echo "   Verifique se o nome está correto dentro da pasta workspaces."; \
		exit 1; \
	fi

	@# 4. Execução do Script
	@echo "🚀 Iniciando o SCutie para o workspace '$(workspace)'..."
	@eval "$$(conda shell.bash hook)" && \
	conda activate cutie-with-point-negative-point-tracking && \
	QT_QPA_PLATFORM=xcb python3 interactive_demo.py --workspace workspaces/$(workspace)
# --- SAM click server (runs in its own conda env, see servers/sam_server/README.md) ---
SAM_ENV ?= sam3
MODEL ?= sam3
SAM_PORT ?= 7263
.PHONY: sam-server sam-server-test
sam-server:
	conda run --no-capture-output -n $(SAM_ENV) python -m servers.sam_server --model $(MODEL) --port $(SAM_PORT) $(if $(CKPT),--checkpoint $(CKPT),)

sam-server-test:
	conda run -n $(SAM_ENV) python -m pytest --confcutdir=servers -q servers/sam_server/tests
