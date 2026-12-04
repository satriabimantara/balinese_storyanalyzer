from balistoryanalyzer.pretrained_models.characterner import LoadPretrainedModels

pretrained_ner_model = LoadPretrainedModels()
m1_model, m2_model = pretrained_ner_model.load_model()
print(m2_model)
