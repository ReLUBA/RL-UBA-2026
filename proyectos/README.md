# Cómo subir tu proyecto

Cada grupo sube su propio proyecto final acá, con un Pull Request.

1. Forkeá este repo (o creá una rama si ya tenés acceso).
2. Creá una carpeta `proyectos/<nombre-del-grupo>/` (ej. `proyectos/grupo-7-pacman/`).
3. Adentro, un solo archivo `meta.json` con este formato (mirá `proyectos/_ejemplo/meta.json`):

```json
{
  "titulo": "Título del proyecto",
  "grupo": "7",
  "resumen": "2-3 líneas: problema, algoritmo(s), resultado principal.",
  "repo": "https://github.com/usuario/repo-del-proyecto",
  "autores": ["Nombre Apellido", "Nombre Apellido"],
  "anio": 2026
}
```

`"grupo"` tiene que ser el número (o letra) de grupo que te asignamos en el cronograma de las presentaciones finales, tal cual (ej. `"7"`, `"X"`), sin la palabra "Grupo". Es la clave que usamos para mostrar el link a tu repo al lado del resumen que ya está publicado.

4. Abrí un Pull Request a `main`. Cuando se mergea, el link a tu repo aparece solo al lado de tu proyecto en la página principal.

No subas datos personales (mail, legajo) ni nada que no quieras público — este repo es público.
