# third_party

`snes9x_render_switch.patch` modifies the snes9x core bundled with
[stable-retro](https://github.com/Farama-Foundation/stable-retro) (skip drawing and audio
synthesis for frames nobody observes; see `scripts/build_snes_core.sh`). As a modification of
snes9x it falls under the [snes9x license](https://github.com/snes9xgit/snes9x/blob/master/LICENSE)
(free for non-commercial use), not under this repository's MIT license.
