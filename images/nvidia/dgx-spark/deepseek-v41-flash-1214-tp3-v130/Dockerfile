# Disabled until the 1214 launch path and all three ranks are qualified.
# Build context is the repo root. Dockerfile.dockerignore limits staged inputs.
FROM nvcr.io/nvidia/cuda:13.0.3-runtime-ubuntu24.04@sha256:760753ab2971b5c4b5ba8e055334e3c1126c3d88597fc702623eae402257e737 AS build
ENV PYTHONDONTWRITEBYTECODE=1
RUN --mount=type=bind,source=images/nvidia/dgx-spark/deepseek-v41-flash-1017-tensorfold/apt-snapshot-install.sh,target=/tmp/apt-snapshot-install.sh \
    bash /tmp/apt-snapshot-install.sh 20261024T000000Z \
      python3=3.12.3-0ubuntu2.1 python3.12=3.12.3-1ubuntu0.17 \
      git=1:2.43.0-1ubuntu7.4 git-man=1:2.43.0-1ubuntu7.4 \
      xz-utils=5.6.1+really5.4.5-1ubuntu0.4 curl=8.5.0-2ubuntu10.16
RUN set -eu; \
    curl -fsSL -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz; \
    echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c -; \
    mkdir /opt/zig; tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1; \
    test "$(/opt/zig/zig version)" = 0.17.0
WORKDIR /upstream
RUN set -eu; \
    commit=cede58cb9607f80edc945678387d8f87ae6221db; \
    git init -q; git config core.autocrlf false; \
    git remote add origin https://github.com/LakyFx/deepseek-v41-flash-exl3-tp3-tp4-spark.git; \
    git config remote.origin.promisor true; git config remote.origin.partialclonefilter blob:none; \
    git fetch -q --depth 1 --filter=blob:none origin "$commit"; \
    git sparse-checkout set --no-cone '/LICENSE' '/THIRD_PARTY_NOTICES.md' '/tensorfold/variants/' \
        '/tensorfold/artifacts/tensorfold-source.tar.gz' '/tensorfold/artifacts/tensorfold-kernels.tar.gz' \
        '/tensorfold/artifacts/kernel-files.json' '/tensorfold/prefill-128/' '/tensorfold/tp3/v130/'; \
    git checkout --detach FETCH_HEAD; test "$(git rev-parse HEAD)" = "$commit"; \
    test -z "$(git status --porcelain)"
COPY scripts/port-tp3-v130.py scripts/tp3_v130_*.py /repo/scripts/
COPY images/nvidia/dgx-spark/deepseek-v41-flash-1017-tensorfold/pb1/ /repo/images/nvidia/dgx-spark/deepseek-v41-flash-1017-tensorfold/pb1/
COPY images/nvidia/dgx-spark/deepseek-v41-flash-1214-tp3-v130/prepare.py images/nvidia/dgx-spark/deepseek-v41-flash-1214-tp3-v130/dependency.lock.json /candidate/
RUN --network=none set -eu; \
    python3 /repo/scripts/port-tp3-v130.py /upstream /stage --materialize; \
    python3 /candidate/prepare.py /upstream/tensorfold /stage /work; \
    mkdir /work/source; tar xzf tensorfold/artifacts/tensorfold-source.tar.gz -C /work/source
# Re-apply every registered object against the base, verify the complete
# tree, run all six checks, then keep the upstream builder's actual receipt.
RUN --network=none python3 tensorfold/variants/build.py build --recipe v130-pb-1214 \
      --build-root /work --out /built --zig /opt/zig/zig \
    || { tail -n 80 /built/build-*.log; exit 1; }

# This digest supplies CUDA, NCCL, RDMA, Pillow, the 1214 encoder,
# 10M RoPE tables and the identical base kernel kit. Preserve the old paths.
FROM ghcr.io/petabridge/tensorfold-deepseek-v4-1-flash-1017-gb10@sha256:913ee5502ac82c71ee1e280d5e27cde5e50c0b62564a88477295d1223f755ce1 AS candidate
WORKDIR /opt/ds41f/recipe
COPY --from=build /built/native/bin/tensorfold-native /built/bin/tf-dsv41-lanes /built/BUILD.json /srv/ds41f-tensorfold/bin-1.3.0-pb/
COPY --from=build /stage/kit/prefill-1.3.0/ /srv/ds41f-tensorfold/kit/prefill-1.3.0/
COPY --from=build /work/404-midm-l10.cubin /srv/ds41f-tensorfold/kit/cubins/
COPY --from=build /upstream/tensorfold/variants/recipes/v130-pb-1214.json /opt/ds41f/recipe/tensorfold/variants/recipes/
COPY --from=build /built/build-*.log /upstream/tensorfold/tp3/v130/PAYLOAD.json /usr/share/doc/ds41f-tp3-v130/
COPY --from=build /upstream/LICENSE /upstream/THIRD_PARTY_NOTICES.md /usr/share/doc/ds41f-tp3-v130/upstream/
COPY --from=build /upstream/tensorfold/tp3/v130/LICENSE.* /upstream/tensorfold/tp3/v130/NOTICE.md /upstream/tensorfold/tp3/v130/PROVENANCE.json /upstream/tensorfold/tp3/v130/IMAGE-CACHE-CREDITS.txt /usr/share/doc/ds41f-tp3-v130/upstream/
COPY --from=build /stage/source/LICENSE /stage/source/NOTICE /stage/source/THIRD_PARTY_NOTICES.md /usr/share/doc/ds41f-tp3-v130/source/
COPY --from=build /stage/source/LICENSES/ /usr/share/doc/ds41f-tp3-v130/source/LICENSES/
COPY images/nvidia/dgx-spark/deepseek-v41-flash-1214-tp3-v130/check.py images/nvidia/dgx-spark/deepseek-v41-flash-1214-tp3-v130/dependency.lock.json /opt/ds41f/v130/
COPY scripts/check-tp3-launch.py scripts/check-tp3-launch-profile.json /opt/ds41f/
RUN --network=none python3 /opt/ds41f/selfcheck.py --full \
    && python3 -B /opt/ds41f/check-tp3-launch.py --install /opt/ds41f/recipe/tensorfold --runtime /srv/ds41f-tensorfold \
    && python3 /opt/ds41f/v130/check.py
LABEL org.opencontainers.image.version="1.3.0-pb" \
      org.opencontainers.image.revision="" \
      io.petabridge.upstream.recipe.commit="cede58cb9607f80edc945678387d8f87ae6221db" \
      io.petabridge.upstream.recipe.tag="v1.3.0" \
      io.petabridge.upstream.recipe.variant="1.3.0" \
      io.petabridge.upstream.recipe.build="v130" \
      io.petabridge.upstream.recipe.manifest.sha256="c1e8200c58fe8095e2aac799a8dd95ac58f5e1609cf9072c7197a67e9c95f354" \
      io.petabridge.recipe.build="v130-pb-1214" \
      io.petabridge.recipe.manifest.sha256="60d53023f11d6ba1b8dc4f693ff3669ae08c84508db2d0de61e9d0594782ebe0" \
      io.petabridge.status="disabled pending three-rank qualification"
CMD ["python3", "/opt/ds41f/v130/check.py"]
