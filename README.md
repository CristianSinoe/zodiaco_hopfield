# Reconocimiento de signos zodiacales con Hopfield (sin imports)

- Entrenamiento Hebb con patrones binarios 0/1 o bipolares -1/1.
- Sin *imports*. Solo `input()`, ciclos y archivos.
- Comparación: etiqueta el patrón recordado contra los almacenados (y sus negados), usando distancia de Hamming.

## Ejecutar

```bash
cd ~/deploy_machine/zodiaco_hopfield
python -m hopfield.main
